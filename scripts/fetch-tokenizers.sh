#!/usr/bin/env bash
# Fetch the tokenizers rtok's parity runs compare, each pinned by revision and
# SHA-256, and convert Kimi's tiktoken.model to a tokenizer.json with
# transformers' TikTokenConverter.
#
# usage: fetch-tokenizers.sh <dir>
# Writes <dir>/{glm,dsv,kimi,qwen4,qwen38,qwen35}/tokenizer.json.
set -euo pipefail

dir=${1:?usage: fetch-tokenizers.sh <dir>}

fetch() {
  local model=$1 repo=$2 revision=$3 file=$4 sha256=$5
  local out
  out="$dir/$model/$(basename "$file")"
  mkdir -p "$dir/$model"
  curl -fsSL --retry 3 -o "$out" \
    "https://huggingface.co/$repo/resolve/$revision/$file"
  echo "$sha256  $out" | sha256sum --check --quiet
}

fetch glm zai-org/GLM-5.3-Flash 46a050bec13002ad29ee795c16e61cf4fa3c4a9c \
  tokenizer.json 19e773648cb4e65de8660ea6365e10acca112d42a854923df93db4a6f333a82d
fetch dsv deepseek-ai/DeepSeek-V4.1-Flash-1017 08c8657f02291e11b6f6b63e0e16014f8e748518 \
  tokenizer.json c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b
# Qwen4 ships tiktoken files; its HF-format tokenizer is in tokenizer-compat/.
fetch qwen4 Qwen/Qwen4-35B-A3B c93e56b88723044caa5fb44d752795e41f7a0cc8 \
  tokenizer-compat/tokenizer.json acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e
# Qwen3.8's tokenizer, and the one Qwen3.5 and Qwen3.6 share (the same pipeline, 7 fewer added tokens).
fetch qwen38 Qwen/Qwen3.8-27B-FP8 017b9c7af6b5689d5dd426a76e0bc077eb5ca20a \
  tokenizer.json 0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3
fetch qwen35 Qwen/Qwen3.5-9B c202236235762e1c871ad0ccb60c8ee5ba337b9a \
  tokenizer.json 5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42

kimi=(moonshotai/Kimi-K3.1-Pro d9e99b0792a5e93b78ea9bea62a68167e36ddd9e)
fetch kimi "${kimi[@]}" tiktoken.model b6c497a7469b33ced9c38afb1ad6e47f03f5e5dc05f15930799210ec050c5103
fetch kimi "${kimi[@]}" tokenizer_config.json 9fc322181b8ec44236e148916aea4b6c2467b66ded7bfaff0efe623ad750b852
fetch kimi "${kimi[@]}" tokenization_kimi.py 204ee39fbf13a6d6608b0d3ca1b4b04a14ac5f0a062a7fdee02e61f5d936f9c6
fetch kimi "${kimi[@]}" encoding_k3.py 367f0a7ab8800f78f7e09dc31e58544ee7fc46eea992ea05b32d53506a921cc5
fetch kimi "${kimi[@]}" config.json d95037631e3f23bf527a9f476f25209b231b46853a84877b9c56d5672b8d1202

# The converter's versions, pinned so the converted file is reproducible.
python3 -m venv "$dir/venv"
"$dir/venv/bin/pip" install --quiet transformers==5.11.0 tiktoken==0.12.0 tokenizers==0.22.2
# An empty TIKTOKEN_CACHE_DIR keeps tiktoken from caching files by path.
TIKTOKEN_CACHE_DIR= "$dir/venv/bin/python" - "$dir/kimi" <<'PY'
import logging
import sys

from transformers import AutoTokenizer
from transformers.convert_slow_tokenizer import TikTokenConverter

logging.disable(logging.WARNING)
kimi = sys.argv[1]
encoding = AutoTokenizer.from_pretrained(kimi, trust_remote_code=True).model
specials = sorted(encoding._special_tokens.items(), key=lambda item: item[1])
TikTokenConverter(
    vocab_file=f"{kimi}/tiktoken.model",
    pattern=encoding._pat_str,
    add_prefix_space=False,
    extra_special_tokens=[token for token, _ in specials],
).converted().save(f"{kimi}/tokenizer.json")
PY
# The bytes this conversion writes with the pinned versions.
echo "014abe86ef71625d4f2c9abf4c8ff08275d894402f95deca9d710b973736ea1c  $dir/kimi/tokenizer.json" \
  | sha256sum --check --quiet
