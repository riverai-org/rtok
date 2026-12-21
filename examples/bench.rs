//! Single-thread encode latency of rtok against HF `tokenizers` on 8 KiB prompts.
//!
//! usage: cargo run --release --example bench -- <tokenizer.json> <name>=<file>...
//!
//! Each file is cut into prompts of about 8 KiB at character boundaries. Every prompt is first
//! encoded by both and the IDs compared; then each prompt is encoded `ROUNDS` times by each, on
//! this thread, and the median time per prompt is printed. rtok uses its default engine for this
//! CPU (`RTOK_PRETOK` overrides it); HF runs `Tokenizer::encode(prompt, false)`.
use std::hint::black_box;
use std::time::Instant;

const PROMPT_BYTES: usize = 8 << 10;
const ROUNDS: usize = 15;

/// `text` cut into pieces of about `size` bytes, each ending at a character boundary.
fn prompts(text: &str, size: usize) -> Vec<&str> {
    let mut out = vec![];
    let mut start = 0;
    while start < text.len() {
        let mut end = (start + size).min(text.len());
        while !text.is_char_boundary(end) {
            end += 1;
        }
        out.push(&text[start..end]);
        start = end;
    }
    out
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

/// Median over rounds of the mean time per prompt, in microseconds.
fn time(prompts: &[&str], mut encode: impl FnMut(&str)) -> f64 {
    let rounds = (0..ROUNDS)
        .map(|_| {
            let t = Instant::now();
            for p in prompts {
                encode(p);
            }
            t.elapsed().as_secs_f64() * 1e6 / prompts.len() as f64
        })
        .collect();
    median(rounds)
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some((path, inputs)) = args.split_first().filter(|(_, inputs)| !inputs.is_empty()) else {
        eprintln!("usage: bench <tokenizer.json> <name>=<file>...");
        std::process::exit(2);
    };
    let fast = rtok::Tokenizer::from_file(path).unwrap_or_else(|e| panic!("rtok: {e}"));
    let hf = tokenizers::Tokenizer::from_file(path).unwrap_or_else(|e| panic!("HF: {e}"));
    println!("# {path}: rtok {:?} engine", fast.engine());
    println!("input\tprompts\trtok_us\thf_us\tspeedup");
    for input in inputs {
        let (name, file) = input.split_once('=').unwrap_or((input, input));
        let text = std::fs::read_to_string(file).unwrap_or_else(|e| panic!("{file}: {e}"));
        let prompts = prompts(&text, PROMPT_BYTES);
        for p in &prompts {
            let want = hf.encode(*p, false).unwrap();
            assert_eq!(fast.encode(p), want.get_ids(), "{name}: IDs differ");
        }
        let ours = time(&prompts, |p| {
            black_box(fast.encode(black_box(p)));
        });
        let theirs = time(&prompts, |p| {
            black_box(hf.encode(black_box(p), false).unwrap());
        });
        println!(
            "{name}\t{}\t{ours:.1}\t{theirs:.1}\t{:.1}",
            prompts.len(),
            theirs / ours
        );
    }
}
