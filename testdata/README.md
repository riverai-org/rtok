# Test tokenizers

`glm.json`, `dsv.json`, `qwen4.json` and `qwen38.json` are each a model's
public `tokenizer.json` with its vocabulary cut to the tokens its first 3,000
merges make (`scripts/trim-tokenizers.py`). The normalizer, pre-tokenizer,
added tokens, post-processor and decoder are unchanged.

`kimi.json` is synthetic (`scripts/synth-kimi-fixture.py`). It has the pipeline
of the `tokenizer.json` that `scripts/fetch-tokenizers.sh` converts from Kimi
K3.1's `tiktoken.model`: the pre-tokenizer pattern, the BPE options, the
added-token options, the post-processor and the decoder. Its vocabulary and
merges are learned from text written for the script, and its 256 special
tokens have made-up names; it holds no vocabulary, merges or special-token
names from Kimi. `scripts/parity.sh` compares rtok with HF on Kimi's real
tokenizer.

To regenerate them:

```sh
scripts/fetch-tokenizers.sh tokenizers
scripts/trim-tokenizers.py tokenizers testdata
tokenizers/venv/bin/python scripts/synth-kimi-fixture.py tokenizers testdata
```

| file | source (Hugging Face repository, revision) | licence |
|---|---|---|
| `glm.json` | `zai-org/GLM-5.3-Flash` `46a050bec13002ad29ee795c16e61cf4fa3c4a9c`, `tokenizer.json` | MIT ([`licenses/GLM-5.3-Flash.LICENSE`](licenses/GLM-5.3-Flash.LICENSE)) |
| `dsv.json` | `deepseek-ai/DeepSeek-V4.1-Flash-1017` `08c8657f02291e11b6f6b63e0e16014f8e748518`, `tokenizer.json` | MIT ([`licenses/DeepSeek-V4.1-Flash-1017.LICENSE`](licenses/DeepSeek-V4.1-Flash-1017.LICENSE)) |
| `qwen4.json` | `Qwen/Qwen4-35B-A3B` `c93e56b88723044caa5fb44d752795e41f7a0cc8`, `tokenizer-compat/tokenizer.json` | Apache-2.0 ([`licenses/Qwen4-35B-A3B.LICENSE`](licenses/Qwen4-35B-A3B.LICENSE)) |
| `qwen38.json` | `Qwen/Qwen3.8-27B-FP8` `017b9c7af6b5689d5dd426a76e0bc077eb5ca20a`, `tokenizer.json` | Apache-2.0 ([`licenses/Qwen3.8-27B-FP8.LICENSE`](licenses/Qwen3.8-27B-FP8.LICENSE)) |
| `kimi.json` | synthetic, `scripts/synth-kimi-fixture.py` | rtok's |

The licence files under `licenses/` are copied, at the revision above, from
each model's repository.

None of these files ship in the crate package (`Cargo.toml` excludes
`testdata/`).
