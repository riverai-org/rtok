//! rtok against HF tokenizers on every supported model's tokenizer pipeline.
//!
//! `testdata/` holds a `tokenizer.json` for each model (testdata/README.md):
//! the real one with the vocabulary cut to its first merges for GLM-5.3,
//! DeepSeek V4.1, Qwen4 and Qwen3.8 (`scripts/trim-tokenizers.py`), and a synthetic one
//! with Kimi's pipeline (`scripts/synth-kimi-fixture.py`). Every case compares
//! the token IDs of three encodings, the offsets and word IDs, the decode of
//! those IDs, `encode_plain` and the pre-tokenizer's splits. The real full
//! vocabularies are compared by `scripts/parity.sh`.

use rtok::Model;

/// Short texts that exercise each pattern's alternatives.
const CORPUS: &[&str] = &[
    "",
    "The capital of France is Paris.",
    "don't can't WON'T it's I'LL we're they've",
    "  leading and   internal   spaces\tand\ttabs\n\nnewlines  \r\n",
    "水的沸点是一百摄氏度。今天天气怎么样？ひらがな カタカナ ー・",
    "Кими говорит по-русски, 日本語も話せます, 한국어도 가능합니다",
    "🌊🚣‍♀️ emoji with ZWJ 👨‍👩‍👧‍👦 and skin tones 👍🏽",
    "1234567890 3.14159 1e-9 0x7f 1_000_000 ١٢٣ 一二三",
    "def f(x):\n    return {k: v for k, v in x.items() if v > 0}\n",
    "{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Tokyo\",\"days\":3}}",
    "mixed \u{0} control \u{1b}[0m bytes \u{7f} and \u{fffd} replacement",
    "a\u{a0}b\u{3000}c\u{2028}d\u{85}e\u{1c}f\u{200b}g",
    "e\u{301}  combining\u{308} marks\u{20dd}",
    // Text NFC changes: decomposed letters, marks out of canonical order, singletons and
    // composition exclusions, conjoining jamo, and a mark that composes with an added token's end.
    "Cafe\u{301} A\u{30a} \u{212b} \u{2126} \u{f900} a\u{301}\u{316} =\u{338} \u{958}\u{93c}",
    "\u{1100}\u{1161}\u{11a8} \u{645}\u{651}\u{64e} \u{3b1}\u{313}\u{301} \u{b47}\u{b3e} \u{304b}\u{3099}",
    "<think>\u{338}</think>\u{338} <|im_end|>\u{338}\n\u{301}x",
    "मैं हिन्दी बोलता हूँ। क़लम ज़रूर فَتْحَة مُحَمَّد ภาษาไทย Tiếng Việt",
];

/// Pieces random texts are built from: structure, scripts, whitespace and
/// the tokenizer's own added tokens with fragments of them.
fn pools(added: &[String]) -> Vec<String> {
    let mut pool: Vec<String> = [
        "a",
        "Z",
        "the",
        "The",
        "'s",
        "'S",
        "'ll",
        "'ve",
        "'re",
        "'d",
        "'m",
        "'t",
        "ſ",
        "K",
        " ",
        "  ",
        "\t",
        "\n",
        "\r\n",
        "\u{a0}",
        "\u{3000}",
        "\u{2028}",
        "\u{85}",
        ".",
        ",",
        "!?",
        "...",
        "(",
        "}",
        "\"",
        "<",
        "|",
        ">",
        "｜",
        "▁",
        "0",
        "12",
        "345",
        "6789",
        "١٢",
        "水",
        "沸点",
        "あ",
        "ア",
        "ー",
        "\u{9fa5}",
        "\u{9fa6}",
        "\u{3040}",
        "\u{3097}",
        "한국",
        "é",
        "e\u{301}",
        "\u{301}",
        "\u{316}",
        "\u{338}",
        "\u{3099}",
        "\u{958}",
        "\u{93c}",
        "\u{1100}",
        "\u{1161}",
        "\u{11a8}",
        "\u{651}\u{64e}",
        "\u{212b}",
        "\u{f900}",
        "😀",
        "👍🏽",
        "\u{200d}",
        "Ｆｕｌｌ",
        "ß",
        "İ",
        "ǅ",
        "ʰ",
        "\u{1}",
        "\u{7f}",
        "\u{10ffff}",
    ]
    .iter()
    .map(|piece| piece.to_string())
    .collect();
    for token in added {
        pool.push(token.clone());
        let mid = token
            .char_indices()
            .nth(token.chars().count() / 2)
            .map_or(0, |(at, _)| at);
        pool.push(token[..mid].to_string());
        pool.push(token[mid..].to_string());
    }
    pool
}

/// xorshift64*: the same texts on every platform.
struct Rng(u64);

impl Rng {
    fn below(&mut self, n: usize) -> usize {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        (self.0.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 33) as usize % n
    }
}

fn fuzz(added: &[String], cases: usize) -> Vec<String> {
    let pool = pools(added);
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    (0..cases)
        .map(|_| {
            let mut text = String::new();
            for _ in 0..1 + rng.below(24) {
                let piece = &pool[rng.below(pool.len())];
                for _ in 0..1 + rng.below(3) * rng.below(4) {
                    text.push_str(piece);
                }
            }
            text
        })
        .collect()
}

fn check(name: &str, model: Model) {
    let path = format!(
        "{}/testdata/{name}.json",
        std::env::var("CARGO_MANIFEST_DIR").expect("cargo sets this")
    );
    let json = std::fs::read(&path).unwrap_or_else(|e| panic!("read {path}: {e}"));
    let load =
        || rtok::Tokenizer::from_json(&json).unwrap_or_else(|e| panic!("rtok refused {path}: {e}"));
    let default = load();
    assert_eq!(default.model(), model, "{name}");
    // Every pre-tokenizer engine this CPU runs for the pattern, not only the
    // default one: on x86 that is the DFA, the hand-written matcher (what
    // non-x86 CPUs without a SIMD mode use) and each SIMD mode; on AArch64 it
    // includes NEON.
    let mut engines = vec![rtok::Engine::Dfa];
    if default.pattern() == rtok::Pattern::Llama3 {
        engines.push(rtok::Engine::Hand);
    }
    if matches!(
        default.pattern(),
        rtok::Pattern::Llama3
            | rtok::Pattern::Qwen4
            | rtok::Pattern::Kimi
            | rtok::Pattern::DeepSeek
    ) {
        engines.extend(
            rtok::simd::Mode::all()
                .into_iter()
                .filter(|mode| mode.supported())
                .map(rtok::Engine::Simd),
        );
    }
    assert!(engines.contains(&default.engine()), "{name}: {engines:?}");
    let hf = tokenizers::Tokenizer::from_bytes(&json).unwrap();
    let mut hf_text = hf.clone();
    hf_text.set_encode_special_tokens(true);
    // The tokenizer without its added tokens, which `encode_plain` gives.
    let hf_plain = {
        let mut config: serde_json::Value = serde_json::from_slice(&json).unwrap();
        config["added_tokens"] = serde_json::json!([]);
        tokenizers::Tokenizer::from_bytes(config.to_string()).unwrap()
    };

    let added: Vec<String> = hf
        .get_added_tokens_decoder()
        .into_values()
        .map(|token| token.content)
        .collect();
    let mut texts: Vec<String> = CORPUS.iter().map(|text| text.to_string()).collect();
    texts.extend(
        added
            .iter()
            .map(|token| format!("x{token}y {token}{token}")),
    );
    texts.extend(fuzz(&added, 3_000));

    let mut mismatches = Vec::new();
    for engine in engines {
        let mut fast = load();
        fast.set_engine(engine).unwrap();
        for text in &texts {
            let mut split = tokenizers::PreTokenizedString::from(text.as_str());
            if let Some(pre) = hf.get_pre_tokenizer() {
                tokenizers::PreTokenizer::pre_tokenize(pre, &mut split).unwrap();
            }
            let want: Vec<(usize, usize)> = split
                .get_splits(
                    tokenizers::OffsetReferential::Original,
                    tokenizers::OffsetType::Byte,
                )
                .into_iter()
                .map(|(_, range, _)| range)
                .collect();
            if fast.pieces(text.as_bytes()) != want {
                mismatches.push(format!("{engine:?} pieces {text:?}"));
            }
            let mut plain = Vec::new();
            fast.encode_plain(text.as_bytes(), &mut plain);
            if plain != hf_plain.encode(text.as_str(), false).unwrap().get_ids() {
                mismatches.push(format!("{engine:?} encode_plain {text:?}"));
            }
            // rtok's encode against HF's without and with `add_special_tokens` (rtok refuses a
            // post-processor that adds tokens, so both are its one encode), and with special
            // tokens encoded as text.
            for (split_special, add_special_tokens, reference) in [
                (true, false, &hf),
                (true, true, &hf),
                (false, false, &hf_text),
            ] {
                let case = format!(
                    "{engine:?} split_special={split_special} add_special_tokens={add_special_tokens} {text:?}"
                );
                let want = reference.encode(text.as_str(), add_special_tokens).unwrap();
                let ids = fast.encode_with(text, split_special);
                if ids != want.get_ids() {
                    mismatches.push(case);
                    continue;
                }
                // The rest of HF's `Encoding`: offsets and word ids, or none for text the
                // normalizer changes.
                if !add_special_tokens
                    && !match fast.encode_with_offsets(text, split_special) {
                        Some(encoded) => same_encoding(&encoded, &want),
                        None => normalizes(&hf, &fast, text, split_special),
                    }
                {
                    mismatches.push(format!("offsets {case}"));
                }
                for skip in [false, true] {
                    if fast.decode(&ids, skip) != hf.decode(&ids, skip).unwrap() {
                        mismatches.push(format!("{engine:?} decode(skip={skip}) {text:?}"));
                    }
                }
            }
        }
    }
    assert!(
        mismatches.is_empty(),
        "{name}: {} of {} texts differ: {:?}",
        mismatches.len(),
        texts.len(),
        &mismatches[..mismatches.len().min(5)]
    );
}

/// Whether HF's normalizer changes any stretch of `text` between added tokens.
fn normalizes(
    hf: &tokenizers::Tokenizer,
    fast: &rtok::Tokenizer,
    text: &str,
    split_special: bool,
) -> bool {
    let Some(normalizer) = hf.get_normalizer() else {
        return false;
    };
    fast.added_segments(text, split_special)
        .into_iter()
        .any(|segment| match segment {
            rtok::AddedSegment::Text(a, b) => {
                let mut normalized = tokenizers::NormalizedString::from(&text[a..b]);
                tokenizers::Normalizer::normalize(normalizer, &mut normalized).unwrap();
                normalized.get() != &text[a..b]
            }
            rtok::AddedSegment::Tok(..) => false,
        })
}

/// Whether rtok's offsets and word ids are HF's, with the same ids.
fn same_encoding(encoded: &rtok::Encoded, want: &tokenizers::Encoding) -> bool {
    encoded.ids == want.get_ids()
        && encoded.offsets == want.get_offsets()
        && encoded
            .words
            .iter()
            .map(|&word| Some(word))
            .eq(want.get_word_ids().iter().copied())
}

#[test]
fn glm_matches_hf() {
    check("glm", Model::Glm);
}

#[test]
fn deepseek_matches_hf() {
    check("dsv", Model::DeepSeek);
}

#[test]
fn kimi_matches_hf() {
    check("kimi", Model::Kimi);
}

#[test]
fn qwen4_matches_hf() {
    check("qwen4", Model::Qwen4);
}

#[test]
fn qwen38_matches_hf() {
    check("qwen38", Model::Qwen35);
}

/// HF matches `normalized` added tokens in the normalized text, rtok in the raw text: rtok refuses
/// the two together.
#[test]
fn refuses_normalized_added_tokens_with_a_normalizer() {
    let mut json = fixture("qwen38");
    assert!(loads(&json));
    json["added_tokens"][0]["normalized"] = true.into();
    assert!(!loads(&json));
    json["normalizer"] = serde_json::Value::Null;
    assert!(loads(&json));
}

/// With Kimi's chunking on, rtok encodes what HF encodes piece by piece over
/// `kimi::encode_chunks`, the reference's split.
#[test]
fn kimi_chunking_matches_hf_per_chunk() {
    let path = format!(
        "{}/testdata/kimi.json",
        std::env::var("CARGO_MANIFEST_DIR").unwrap()
    );
    let json = std::fs::read(path).unwrap();
    let mut fast = rtok::Tokenizer::from_json(&json).unwrap();
    fast.set_kimi_chunking(true);
    let hf = tokenizers::Tokenizer::from_bytes(&json).unwrap();
    let texts = [
        "a".repeat(60_000),
        format!("{}x", " ".repeat(30_000)),
        "1234567890".repeat(3_000),
        format!("{}<|end_of_turn|>{}", "a".repeat(24_995), "a".repeat(10)),
        "Grüße aus Köln, 水の沸点. ".repeat(20_000),
    ];
    for text in &texts {
        let want: Vec<u32> = rtok::kimi::encode_chunks(text)
            .into_iter()
            .flat_map(|range| hf.encode(&text[range], false).unwrap().get_ids().to_vec())
            .collect();
        assert_eq!(fast.encode(text), want, "{:?}", &text[..16]);
        assert_ne!(rtok::kimi::encode_chunks(text).len(), 1);
    }
}

fn fixture(name: &str) -> serde_json::Value {
    let path = format!(
        "{}/testdata/{name}.json",
        std::env::var("CARGO_MANIFEST_DIR").unwrap()
    );
    serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
}

fn loads(json: &serde_json::Value) -> bool {
    rtok::Tokenizer::from_json(json.to_string().as_bytes()).is_ok()
}

#[test]
fn offsets_are_given_only_where_hf_does_not_trim_them() {
    let text = "Hi  there, world";
    let mut json = fixture("glm");
    for trim in [false, true] {
        json["post_processor"]["trim_offsets"] = trim.into();
        let bytes = json.to_string();
        let fast = rtok::Tokenizer::from_json(bytes.as_bytes()).unwrap();
        let hf = tokenizers::Tokenizer::from_bytes(bytes.as_bytes()).unwrap();
        let want = hf.encode(text, false).unwrap();
        // Trimming changes HF's offsets, not its ids.
        assert_eq!(fast.encode(text), want.get_ids(), "trim_offsets {trim}");
        match fast.encode_with_offsets(text, true) {
            Some(encoded) => {
                assert!(!trim, "rtok gave offsets HF trims");
                assert!(same_encoding(&encoded, &want));
            }
            None => assert!(trim, "rtok refused offsets HF does not trim"),
        }
    }
}

/// rtok implements neither truncation nor padding, so it refuses a file that sets them.
#[test]
fn refuses_truncation_and_padding() {
    let plain = fixture("glm");
    assert!(loads(&plain));
    let mut truncated = plain.clone();
    truncated["truncation"] = serde_json::json!({"direction":"Right","max_length":2,"strategy":"LongestFirst","stride":0});
    assert!(!loads(&truncated));
    let mut padded = plain;
    padded["padding"] = serde_json::json!({"strategy":{"Fixed":8},"direction":"Right",
        "pad_to_multiple_of":null,"pad_id":0,"pad_type_id":0,"pad_token":"[PAD]"});
    assert!(!loads(&padded));
}

/// HF gives an added token outside the vocabulary the next id up, whatever the file says; rtok
/// refuses a file whose ids HF would not keep.
#[test]
fn refuses_added_token_ids_hf_reassigns() {
    let mut json = fixture("glm");
    json["added_tokens"][0]["id"] = serde_json::json!(10_000);
    assert!(!loads(&json));
    let hf = tokenizers::Tokenizer::from_bytes(json.to_string().as_bytes()).unwrap();
    let content = json["added_tokens"][0]["content"].as_str().unwrap();
    assert_ne!(hf.token_to_id(content), Some(10_000));
}

/// A post-processor that adds tokens, here a template that puts a special token before the text,
/// changes what HF's `encode(text, true)` gives. rtok has no such step, so it refuses the file,
/// whether the template stands alone or follows the `ByteLevel` step in a `Sequence`.
#[test]
fn refuses_post_processors_that_add_tokens() {
    let json = fixture("glm");
    assert!(loads(&json));
    let special = &json["added_tokens"][0];
    let name = special["content"].as_str().unwrap();
    let id = u32::try_from(special["id"].as_u64().unwrap()).unwrap();
    let mut template = serde_json::json!({
        "type": "TemplateProcessing",
        "single": [{"SpecialToken": {"id": name, "type_id": 0}}, {"Sequence": {"id": "A", "type_id": 0}}],
        "pair": [{"Sequence": {"id": "A", "type_id": 0}}, {"Sequence": {"id": "B", "type_id": 1}}],
    });
    template["special_tokens"][name] =
        serde_json::json!({"id": name, "ids": [id], "tokens": [name]});
    let sequence = serde_json::json!({
        "type": "Sequence",
        "processors": [json["post_processor"].clone(), template.clone()],
    });
    for post in [template, sequence] {
        let mut with_template = json.clone();
        with_template["post_processor"] = post;
        let hf = tokenizers::Tokenizer::from_bytes(with_template.to_string()).unwrap();
        let plain = hf.encode("Hi there", false).unwrap();
        let added = hf.encode("Hi there", true).unwrap();
        assert_eq!(added.get_ids(), [&[id], plain.get_ids()].concat());
        assert!(!loads(&with_template));
    }
}

/// A zero cut target still advances.
#[test]
fn zero_cut_target_terminates() {
    let json = fixture("glm").to_string();
    let fast = rtok::Tokenizer::from_json(json.as_bytes()).unwrap();
    let text = "a b\nc d e";
    assert_eq!(fast.encode_cut(text, true, 0), fast.encode(text));
}

/// HF keeps one entry per added token, with the properties it saw last; rtok refuses a repeat.
#[test]
fn refuses_repeated_added_tokens() {
    let mut json = fixture("glm");
    let first = json["added_tokens"][0].clone();
    let mut repeat = first.clone();
    repeat["normalized"] = serde_json::json!(!first["normalized"].as_bool().unwrap());
    json["added_tokens"].as_array_mut().unwrap().push(repeat);
    assert!(!loads(&json));
}

/// A damaged `tokenizer.json` (cut short, or one byte changed) never panics
/// rtok's loader. rtok refuses it, or, when HF loads the same bytes too, it
/// encodes exactly as HF does: rtok accepts no tokenizer it does not reproduce.
#[test]
fn damaged_tokenizer_json_is_refused_or_reproduced() {
    for name in ["glm", "dsv", "kimi", "qwen4", "qwen38"] {
        let json = serde_json::to_vec(&fixture(name)).unwrap();
        let mut damaged = Vec::new();
        for k in 1..=64 {
            damaged.push(json[..json.len() * k / 65].to_vec());
        }
        let mut x = 0x2545_f491_4f6c_dd1du64;
        for _ in 0..64 {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let mut bytes = json.clone();
            let at = (x as usize) % bytes.len();
            bytes[at] = bytes[at].wrapping_add(1 + (x >> 32) as u8 % 254);
            damaged.push(bytes);
        }
        let mut reproduced = 0;
        for bytes in &damaged {
            let fast = std::panic::catch_unwind(|| rtok::Tokenizer::from_json(bytes))
                .unwrap_or_else(|_| panic!("{name}: rtok's loader panicked"));
            let (Ok(fast), Ok(hf)) = (fast, tokenizers::Tokenizer::from_bytes(bytes)) else {
                continue;
            };
            for text in CORPUS {
                let want = hf.encode(*text, false).unwrap();
                assert_eq!(fast.encode(text), want.get_ids(), "{name}: {text:?}");
            }
            reproduced += 1;
        }
        assert!(reproduced < damaged.len(), "{name}: no damage was refused");

        // A vocabulary id rtok cannot index: one far past the vocabulary's size (rtok sizes its id
        // tables by the largest id), or one past u32 (HF's id type). rtok refuses both before
        // allocating, and HF serves alone.
        let fixture = fixture(name);
        let vocab = fixture["model"]["vocab"].as_object().unwrap();
        let (lowest, _) = vocab
            .iter()
            .min_by_key(|(_, id)| id.as_u64().unwrap())
            .unwrap();
        for id in [3 * vocab.len() as u64 + 1_000, u64::from(u32::MAX) + 1] {
            let mut sparse = fixture.clone();
            sparse["model"]["vocab"][lowest.as_str()] = id.into();
            let bytes = serde_json::to_vec(&sparse).unwrap();
            assert!(
                rtok::Tokenizer::from_json(&bytes).is_err(),
                "{name}: id {id} was not refused"
            );
        }
    }
}

/// One tokenizer shared by many threads gives each thread the ids one thread
/// gets.
#[test]
fn concurrent_encodes_match_one_thread() {
    for name in ["glm", "dsv", "kimi", "qwen4", "qwen38"] {
        let json = serde_json::to_vec(&fixture(name)).unwrap();
        let fast = rtok::Tokenizer::from_json(&json).unwrap();
        let added: Vec<String> = fast
            .added_tokens()
            .iter()
            .map(|(bytes, _)| String::from_utf8_lossy(bytes).into_owned())
            .collect();
        let texts = fuzz(&added, 400);
        let want: Vec<Vec<u32>> = texts.iter().map(|t| fast.encode(t)).collect();
        std::thread::scope(|scope| {
            for thread in 0..16 {
                let (fast, texts, want) = (&fast, &texts, &want);
                scope.spawn(move || {
                    for round in 0..texts.len() {
                        let i = (thread * 131 + round * 7) % texts.len();
                        assert_eq!(fast.encode(&texts[i]), want[i], "{name} {thread} {i}");
                    }
                });
            }
        });
    }
}

/// Three-mode `SimdCap` (`Scalar`, `Bits128`, `Native`) parity against HF `tokenizers` across all
/// four patterns and every model (`glm`, `dsv`, `kimi`, `qwen4`, `qwen38`), covering
/// English, code, JSON, Chinese, mixed, contractions, combining marks, and special tokens for both
/// `encode` and `encode_with_offsets`.
#[test]
fn three_mode_simd_cap_matches_hf_across_all_models() {
    let configs: Vec<(&str, serde_json::Value)> = ["glm", "dsv", "kimi", "qwen4", "qwen38"]
        .into_iter()
        .map(|name| (name, fixture(name)))
        .collect();

    let extra_samples = [
        "The quick brown fox jumps over the lazy dog. Don't stop, we've got I'LL they're can't won't it's HTTPServer camelCase 1234567890!".to_string(),
        "fn main() {\n    let mut sum = 0usize;\n    for i in 0..100 { sum += i; }\n    println!(\"{sum}\");\n}\n".to_string(),
        "{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Tokyo\",\"days\":3,\"metrics\":[10,20,300,456789]}}".to_string(),
        "水的沸点是一百摄氏度。今天天气怎么样？2026年，人工智能技术取得了显著进展！\n（注：包括中文、English与12345混合文本。）".to_string(),
        "mixed Cafe\u{301} e\u{301} a\u{301}\u{316} 'ſ 😀🌊👨‍👩‍👧‍👦 水の沸点 ひらがな カタカナ \x00\x01\x7f  \t  and a long ASCII tail exceeding sixty-four bytes so SIMD and SWAR windows both execute cleanly!".to_string(),
    ];

    for (name, cfg) in &configs {
        let json = serde_json::to_vec(cfg).unwrap();
        let hf = tokenizers::Tokenizer::from_bytes(&json).unwrap();
        let mut hf_nosplit = hf.clone();
        hf_nosplit.set_encode_special_tokens(true);
        let added: Vec<String> = hf
            .get_added_tokens_decoder()
            .into_values()
            .map(|token| token.content)
            .collect();
        let mut texts: Vec<String> = CORPUS.iter().map(|s| s.to_string()).collect();
        texts.extend(extra_samples.iter().cloned());
        texts.extend(added.iter().take(32).map(|t| {
            format!("prefix {t} middle {t} suffix over sixty four bytes of trailing ascii text")
        }));
        texts.extend(fuzz(&added, 400));

        for cap in [
            rtok::SimdCap::Scalar,
            rtok::SimdCap::Bits128,
            rtok::SimdCap::Native,
        ] {
            let mut fast = rtok::Tokenizer::from_json(&json).unwrap();
            fast.set_simd_cap(cap);
            assert_eq!(fast.simd_cap(), cap);
            for text in &texts {
                // As in `check`: rtok's encode against HF's without and with
                // `add_special_tokens`, and with special tokens encoded as text.
                for (split_special, add_special_tokens, reference) in [
                    (true, false, &hf),
                    (true, true, &hf),
                    (false, false, &hf_nosplit),
                ] {
                    let case = format!(
                        "{name} {cap:?} split_special={split_special} add_special_tokens={add_special_tokens}"
                    );
                    let want = reference.encode(text.as_str(), add_special_tokens).unwrap();
                    let ids = fast.encode_with(text, split_special);
                    assert_eq!(ids, want.get_ids(), "{case} ids mismatch on {text:?}");
                    if !add_special_tokens {
                        match fast.encode_with_offsets(text, split_special) {
                            Some(encoded) => assert!(
                                same_encoding(&encoded, &want),
                                "{case} offsets mismatch on {text:?}"
                            ),
                            None => assert!(
                                normalizes(&hf, &fast, text, split_special),
                                "{case} unexpectedly dropped offsets on {text:?}"
                            ),
                        }
                    }
                }
            }
        }
    }
}
