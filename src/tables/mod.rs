//! Generated tables: `rtok-gen <dir>` (`tools/gen.rs`) writes the DFAs and
//! `rtok-gen-classes` (`tools/gen_classes.rs`) the Llama-3 class table, both
//! with `--features gen`, then rustfmt formats them. They encode Unicode character properties
//! (Unicode Character Database, `LICENSE-UNICODE`).
pub mod deepseek_dfa;
pub mod kimi_dfa;
pub mod llama3_classes;
pub mod llama3_dfa;
pub mod qwen4_dfa;
