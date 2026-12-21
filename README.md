# rtok

rtok is a byte-level BPE encoder for the tokenizers of a few open-weight models. It produces the same token IDs as the model's reference tokenizer, and it refuses any tokenizer file it cannot reproduce exactly.

| model | tokenizer file | reference |
|---|---|---|
| GLM-5.3 (`zai-org/GLM-5.3-Flash`) | `tokenizer.json` | HF `tokenizers` |
| DeepSeek V4.1 (`deepseek-ai/DeepSeek-V4.1-Flash-1017`) | `tokenizer.json` | HF `tokenizers` |
| Kimi K3.1 (`moonshotai/Kimi-K3.1-Pro`) | the `tokenizer.json` converted from `tiktoken.model` (`scripts/fetch-tokenizers.sh`) | HF `tokenizers` |
| Kimi K3.1 | `tiktoken.model`, `tokenizer_config.json`, `tokenization_kimi.py` | the checkpoint's `TikTokenTokenizer.encode` |
| Qwen4 (`Qwen/Qwen4-35B-A3B`) | `tokenizer-compat/tokenizer.json` | HF `tokenizers` |
| Qwen3.5 and Qwen3.6 (`Qwen/Qwen3.5-9B`; Qwen3.6's file is the same) | `tokenizer.json` | HF `tokenizers` |
| Qwen3.8 (`Qwen/Qwen3.8-27B-FP8`; Qwen3.5's pipeline with 7 more added tokens) | `tokenizer.json` | HF `tokenizers` |

The loader recognizes the pipeline, not the file name. Each of the following is either matched exactly or refused: the normalizer, every split pattern, the BPE options, the added-token options, the post-processor and the decoder. A Kimi `tokenization_kimi.py` must also carry the supported pattern, special-token count and chunking constants. When rtok refuses a file, use HF `tokenizers` for it.

rtok only encodes and decodes. Its one normalizer is NFC (for Qwen3.5, 3.6 and 3.8); it has no truncation or padding, no training and no Python bindings.

## Use

```rust
let tok = rtok::Tokenizer::from_file("tokenizer.json")?;
let ids = tok.encode("Hello, world!"); // HF `encode(text, add_special_tokens)`
assert_eq!(tok.decode(&ids, false), "Hello, world!");
```

- `encode` matches special tokens in the text, as HF does. `encode_with(text, false)` encodes special-token text as text, like HF's `encode_special_tokens`. rtok refuses a post-processor that adds tokens, so HF's `add_special_tokens` makes no difference to the files it loads.
- `encode_with_offsets` gives the IDs, byte offsets and word IDs of HF's `Encoding`, for a `tokenizer.json` whose post-processor does not trim offsets and for text its normalizer leaves as it is; otherwise it returns `None`.
- `decode`, `decode_bytes` and `decode_stream` (HF's `DecodeStream`) decode.
- With the `parallel` feature, `encode_parallel` encodes one long text on the rayon pool, cut at positions where the pre-tokenizer must split, with the same IDs as `encode_with`.
- `set_simd_cap` caps the SIMD width every stage uses: `SimdCap::Native` (the default: the widest this CPU runs), `Bits128` (SSE2, SSSE3 and SSE4.1 on x86-64, NEON on AArch64; on riscv64 the pre-tokenizer keeps RVV) or `Scalar` (portable code only). Every setting gives the same IDs.

Cargo features: `parallel` (rayon), `flat` (open-addressing vocabulary and merge tables instead of hashbrown), `reference` (HF `tokenizers`, for the parity tool) and `gen` (the table generators).

## Speed

On one core of an AMD EPYC 9654 (Zen 4, AVX-512) in a shared virtual machine, with prompts of 8 KiB and every ID checked against HF, rtok's default engine against HF `tokenizers` 0.23.2's `Tokenizer::encode(prompt, false)` (each prompt set encoded 15 times by each, the median round taken, and the lowest of 3 runs; rtok / HF in microseconds per prompt, and the speedup). Both keep caches of the pieces they have merged, so after the first round these are times with warm caches:

| model, rtok engine | English | code | JSON | Chinese |
|---|---|---|---|---|
| GLM-5.3, AVX-512 | 19 / 1626 µs, 86× | 20 / 1867 µs, 92× | 9 / 1616 µs, 176× | 34 / 1427 µs, 42× |
| DeepSeek V4.1, AVX-512 | 19 / 1905 µs, 98× | 22 / 2872 µs, 129× | 10 / 2617 µs, 259× | 32 / 2202 µs, 70× |
| Kimi K3.1 (`tokenizer.json`), AVX-512 | 22 / 1767 µs, 81× | 20 / 2055 µs, 102× | 9 / 1738 µs, 189× | 35 / 1691 µs, 48× |
| Qwen4, AVX-512 | 19 / 1564 µs, 81× | 23 / 1890 µs, 83× | 11 / 1646 µs, 155× | 33 / 1694 µs, 52× |
| Qwen3.8, AVX-512 | 20 / 1941 µs, 96× | 23 / 2918 µs, 127× | 11 / 2674 µs, 250× | 36 / 2112 µs, 58× |

Inputs: English is *Pride and Prejudice* (Project Gutenberg #1342), Chinese the first 256 KiB of 《西遊記》 (Project Gutenberg #23962), both public domain; code is this crate's `src/*.rs` without the generated tables; JSON is GLM-5.3-Flash's `config.json`. To measure on your machine:

```sh
cargo run --release --example bench -- <tokenizer.json> english=<file> code=<file> ...
```

## How it encodes

1. **Added tokens.** HF's two passes, leftmost-longest. Pass 1 matches `normalized: false` tokens on the raw text. Pass 2 matches `normalized: true` tokens in the gaps pass 1 left.
2. **Normalizer.** None, except NFC for Qwen3.5, 3.6 and 3.8. As in HF, it applies to each stretch of text between the added tokens of pass 1, before the pre-tokenizer, and the normalized text is what is encoded. rtok calls the crate HF normalizes with, `unicode-normalization-alignments` (Unicode 9.0), which Cargo resolves to one version for both. Text is rebuilt only where NFC can change it: ASCII and other characters NFC never acts across (`NFC_Quick_Check=Yes`, combining class 0) split the text into runs, and only a run that fails the quick check goes through NFC. rtok refuses NFC together with `normalized` added tokens, which HF would match in the normalized text.
3. **Pre-tokenizer.** A table-driven DFA for each pattern, generated offline from the pattern (`src/tables`). There is no regex engine at run time. For every pattern a front end classifies 64-byte windows of ASCII text into bitmasks and finds the piece boundaries in them: AVX-512, AVX2 or SSSE3 on x86-64, NEON on AArch64, RVV on riscv64, chosen at run time, and a portable 64-bit (SWAR) version on other CPUs. Non-ASCII text goes to the scalar matcher (the hand-written one for Llama-3, the DFA for the other patterns), and so do ASCII control characters for DeepSeek, whose pattern treats them apart from punctuation.
4. **BPE.** A whole-piece lookup, then merges by rank over token IDs. Pieces of up to 32 bytes use a bitmask scan over stack arrays; longer ones a 4-ary heap of (rank, position). A 256 × 256 table holds the merges of two byte tokens. The result for a piece that is not in the vocabulary is kept in lock-free, write-once tables that every thread shares, so a repeated piece is merged once.
5. **Kimi chunking.** `kimi::encode_chunks` reproduces how `tokenization_kimi.py` cuts long text: blocks of 400,000 code points, cut again inside any run of more than 25,000 whitespace or non-whitespace code points (Python `str.isspace`). A tokenizer loaded from `tiktoken.model` encodes each piece separately, like tiktoken. One loaded from the converted `tokenizer.json` follows HF, which encodes the whole text in one pass; `Tokenizer::set_kimi_chunking` turns the cuts on for it.

`RTOK_PRETOK=dfa|hand|avx512|avx2|sse128|neon|rvv|portable|scalar` overrides the pre-tokenizer engine for measurement. Every engine gives the same IDs.

## Parity

Every claim above rests on comparing rtok with HF `tokenizers`, case by case. There are two levels.

**Unit tests** (`tests/parity.rs`, run by `cargo test`). `testdata/` holds a `tokenizer.json` for each model (see [`testdata/README.md`](testdata/README.md) for sources and licences). For GLM-5.3, DeepSeek V4.1, Qwen4 and Qwen3.8 it is the real file with the vocabulary cut to its first 3,000 merges. The real files are 6–20 MB; the cut ones are 45–250 KB. Everything else in them is unchanged: the normalizer, the pre-tokenizer, the added tokens, the post-processor and the decoder. For Kimi it is synthetic: the pipeline of the real converted file, with a vocabulary of 2,006 tokens (the 256 bytes, and 1,750 learned from text written for it) and 256 made-up special tokens. Each model gets 3,000–4,300 texts: a fixed corpus, every added token in context, and deterministic random strings. Each text is compared with HF in these ways, on every pre-tokenizer engine the CPU runs (and a smaller set of texts at every `SimdCap`):
- the IDs of `encode(text)` against HF's `encode(text, false)` and `encode(text, true)`;
- the IDs with special tokens encoded as text;
- the offsets and word IDs of HF's `Encoding`, with special tokens matched and as text (or no offsets, where HF's normalizer changes the text);
- the decode of those IDs;
- `encode_plain` against HF without its added tokens, and the pre-tokenizer's splits.

A Kimi case also checks the reference chunking. `scripts/trim-tokenizers.py` and `scripts/synth-kimi-fixture.py` regenerate the files from `scripts/fetch-tokenizers.sh`'s download.

**Full vocabularies** (`scripts/parity.sh`). It runs `rtok-parity` (needs `--features reference,parallel`) on the real files, which `scripts/fetch-tokenizers.sh` downloads from Hugging Face, each pinned by revision and SHA-256. It converts Kimi's `tiktoken.model` to a `tokenizer.json` with `transformers`' `TikTokenConverter` at pinned versions, then checks the result's SHA-256.

```sh
scripts/fetch-tokenizers.sh tokenizers
cargo build --release --features reference,parallel --bin rtok-parity
RTOK_PARITY=target/release/rtok-parity scripts/parity.sh tokenizers quick   # or full
```

The suites are deterministic, so every platform generates the same inputs:

| suite | cases |
|---|---|
| `fuzz:<n>:<seed>` | random strings over adversarial pools: ASCII structure, contractions, marks, numbers in many scripts, every Unicode whitespace character, controls, emoji, CJK edges, this tokenizer's added tokens and fragments of them |
| `codepoints` | all 1,112,064 scalar values in 10 contexts |
| `edge` | long and whitespace-free inputs, Kimi chunk boundaries, special tokens at every offset of a cut |
| `corpus:<file>,...` | whole files, plus 8 KiB prompts |
| `decode:<n>:<seed>` | random ID sequences for decode and `DecodeStream` |

Each text case is compared in these views: the IDs of `encode(text)` against HF's `encode(text, false)` and `encode(text, true)`, and with special tokens encoded as text (A, B, C); the IDs, offsets and word IDs of HF's `Encoding`, with special tokens matched and as text, or no offsets where HF's normalizer changes the text (O, P); `encode_plain` against HF without its added tokens (Q); and the pre-tokenizer's splits (S). `rtok-parity --simd-cap=native|128|scalar` runs rtok at that `SimdCap`.

`quick` is `fuzz:20000`, `edge` and a corpus of this crate's own files. `full` adds `fuzz:2000000`, `codepoints` and `decode:200000`.

## Regenerating the tables

The tables come from the patterns and the reference regex engine (Oniguruma), and need `--features gen`:

```sh
cargo run --release --features gen --bin rtok-gen -- src/tables
cargo run --release --features gen --bin rtok-gen-classes > src/tables/llama3_classes.rs
cargo fmt
```

For every class in the HF patterns, `rtok-gen` checks that regex-syntax and Oniguruma agree on every code point. It refuses to write tables on any disagreement.

## License

rtok is licensed under the [Apache License, Version 2.0](LICENSE) (see [NOTICE](NOTICE)). The generated tables in `src/tables/` encode Unicode character properties from the Unicode Character Database, under the [Unicode License v3](LICENSE-UNICODE). The GLM-5.3, DeepSeek V4.1, Qwen4 and Qwen3.8 tokenizer files in `testdata/` are trimmed copies of third-party files under their own licences; the Kimi one is synthetic. None of `testdata/` is part of the crate package; see [`testdata/README.md`](testdata/README.md).
