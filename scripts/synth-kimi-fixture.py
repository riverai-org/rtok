#!/usr/bin/env python3
"""Write rtok's Kimi unit-test tokenizer, testdata/kimi.json: Kimi's pipeline
with a small vocabulary of its own.

The real tokenizer.json that scripts/fetch-tokenizers.sh converts from Kimi's
tiktoken.model gives the pipeline: the pre-tokenizer (Kimi's pattern), the BPE
options, the added-token options, the post-processor and the decoder. The
vocabulary, the merges and the special-token names come from no model:

1. HF tokenizers' BPE trainer learns merges from the text below, split by
   Kimi's pre-tokenizer.
2. Those merges, in order, rank a tiktoken vocabulary: the 256 single bytes
   first, in GPT-2's byte-to-character order (so, as in Kimi's, a byte's id
   is not the byte's value), then each merge's result.
3. The same converter and versions fetch-tokenizers.sh uses turn that
   vocabulary into a tokenizer.json, with 256 made-up special tokens after it,
   as many as Kimi reserves.

The script checks that everything in the result except the vocabulary, the
merges and the special-token names equals the real file. Run it with the
Python that fetch-tokenizers.sh installs, which has the pinned transformers,
tiktoken and tokenizers.

usage: <dir>/venv/bin/python synth-kimi-fixture.py <dir from fetch-tokenizers.sh> <out dir>
"""

from __future__ import annotations

import base64
import json
import os
import sys
import tempfile
from pathlib import Path

from tokenizers import Tokenizer, models, pre_tokenizers, trainers
from transformers.convert_slow_tokenizer import TikTokenConverter, bytes_to_unicode

MERGES = 1750

# Text written for this fixture: prose with contractions and capitals, code,
# JSON, numbers, punctuation runs, whitespace runs, and several scripts,
# including Han, which Kimi's pattern splits on its own.
CORPUS = """\
The stream runs past the old mill, and the miller's daughter counts the boats.
She'll tell you they're late again; I'd say we've waited long enough. IT'S TRUE!
Don't worry: it's only a test, and THEY'LL never know what WE'VE built here.
CamelCaseWords, snake_case_names, kebab-case-names and SCREAMING_SNAKE_CASE.
HTTPServer, XMLHttpRequest, getElementById, parseJSON, toString, iPhone, eBay.
A quick brown fox jumps over the lazy dog; the dog sleeps, the fox runs on.
Numbers: 0 7 42 123 4567 89012 3.14159 2.71828 1e-9 6.02e23 0x7f 0b1010 1_000_000.
Dates and times: 2024-01-31, 12:30:45, 31/12/1999, version 1.2.3-rc.4+build.5.
Prices: $9.99, \u20ac12,50, \u00a3100, \u00a51000, 50% off, 3/4 cup, #1 rank, @user, ~home.
Punctuation runs: ... !!! ??? ?! -- --- ==> <== :: ;; ,, .. () [] {} <> || && ** //.
"Quoted text", 'single quotes', `backticks`, \u201ccurly\u201d and \u2018curly\u2019 quotes.

def encode(text: str) -> list[int]:
    \"\"\"Encode text into token ids.\"\"\"
    ids = []
    for piece in split(text):
        if piece in vocab:
            ids.append(vocab[piece])
        else:
            ids.extend(merge(piece))
    return ids

fn main() {
    let words: Vec<&str> = line.split_whitespace().collect();
    println!("{} words, {} bytes", words.len(), line.len());
}

{"name": "fixture", "version": 2, "tags": ["small", "test"], "size": {"w": 640, "h": 480}, "ok": true, "none": null}
[{"id": 1, "text": "alpha"}, {"id": 2, "text": "beta"}, {"id": 3, "text": "gamma"}]

# Heading
- item one
- item two
  - nested item
1. first
2. second
| col | val |
|-----|-----|
| a   | 1   |

\u4eca\u5929\u5929\u6c14\u5f88\u597d\uff0c\u6211\u4eec\u53bb\u516c\u56ed\u6563\u6b65\u5427\u3002\u6c34\u5728\u4e00\u767e\u6444\u6c0f\u5ea6\u65f6\u6cb8\u817e\u3002\u8fd9\u662f\u4e00\u4e2a\u6d4b\u8bd5\u53e5\u5b50\uff0c\u7528\u6765\u8bad\u7ec3\u5206\u8bcd\u5668\u3002
\u4e2d\u6587\u6587\u672c\u6ca1\u6709\u7a7a\u683c\uff0c\u6240\u4ee5\u6c49\u5b57\u4f1a\u8fde\u5728\u4e00\u8d77\u3002\u5c71\u4e0a\u6709\u6811\uff0c\u6811\u4e0a\u6709\u9e1f\uff0c\u9e1f\u5728\u5531\u6b4c\u3002\u4e00\u4e8c\u4e09\u56db\u4e94\u516d\u4e03\u516b\u4e5d\u5341\u3002
\u3072\u3089\u304c\u306a\u3068\u30ab\u30bf\u30ab\u30ca\u3001\u305d\u3057\u3066\u6f22\u5b57\u3002\u4eca\u65e5\u306f\u3044\u3044\u5929\u6c17\u3067\u3059\u306d\u3002\u30b3\u30fc\u30d2\u30fc\u3092\u98f2\u307f\u307e\u3057\u3087\u3046\u304b\u3002
\ud55c\uad6d\uc5b4 \ubb38\uc7a5\ub3c4 \uc788\uc2b5\ub2c8\ub2e4. \uc624\ub298\uc740 \ub0a0\uc528\uac00 \uc88b\uc2b5\ub2c8\ub2e4. \uc0ac\uacfc \ub450 \uac1c\uc640 \ubc30 \uc138 \uac1c.
\u0420\u0443\u0441\u0441\u043a\u0438\u0439 \u0442\u0435\u043a\u0441\u0442: \u0440\u0435\u043a\u0430 \u0442\u0435\u0447\u0451\u0442 \u043c\u0438\u043c\u043e \u0441\u0442\u0430\u0440\u043e\u0439 \u043c\u0435\u043b\u044c\u043d\u0438\u0446\u044b. \u041f\u0420\u0418\u0412\u0415\u0422, \u043c\u0438\u0440!
\u0395\u03bb\u03bb\u03b7\u03bd\u03b9\u03ba\u03ac: \u03c4\u03bf \u03bd\u03b5\u03c1\u03cc \u03b2\u03c1\u03ac\u03b6\u03b5\u03b9. \u05e2\u05d1\u05e8\u05d9\u05ea: \u05e9\u05dc\u05d5\u05dd \u05e2\u05d5\u05dc\u05dd. \u0627\u0644\u0639\u0631\u0628\u064a\u0629: \u0645\u0631\u062d\u0628\u0627 \u0628\u0627\u0644\u0639\u0627\u0644\u0645.
\u0939\u093f\u0928\u094d\u0926\u0940: \u0928\u092e\u0938\u094d\u0924\u0947 \u0926\u0941\u0928\u093f\u092f\u093e\u0964 \u0e20\u0e32\u0e29\u0e32\u0e44\u0e17\u0e22 \u0e2a\u0e27\u0e31\u0e2a\u0e14\u0e35\u0e04\u0e23\u0e31\u0e1a Ti\u1ebfng Vi\u1ec7t: xin ch\u00e0o th\u1ebf gi\u1edbi.
春天来了，花园里开满了红色和黄色的花。小朋友们在草地上跑来跑去，笑声传得很远。
图书馆每天早上八点开门，晚上九点关门。借书的时候请带上你的学生证。
这个程序把文本切成小块，再把每一块变成数字。数字越少，模型读得越快。
我们在山脚下找到一条小路，沿着小溪一直走，到中午才看见村子。
天气预报说明天有雨，记得带伞。北京、上海、广州和深圳的气温都在下降。
数学课上老师讲了分数、小数和百分数，同学们认真地做笔记。
厨房里有米饭、面条、鸡蛋、青菜和豆腐，晚饭我们做西红柿炒鸡蛋。
火车站人很多，大家排队买票，广播里一遍又一遍地提醒乘客注意安全。
駅の近くに新しいパン屋ができました。毎朝焼きたてのパンが買えます。
東京から大阪まで新幹線で二時間半かかります。窓から富士山が見えました。
Long words: internationalization, characterization, responsibilities, understanding,
implementation, configuration, documentation, transformation, approximately,
unfortunately, Implementation, CONFIGURATION, misunderstanding, overengineering.
Digits elsewhere: \u0661\u0662\u0663 \u0967\u0968\u0969 \uff11\uff12\uff13 \u2460\u2461\u2462 \u2167 \u00bd.
Accents: caf\u00e9, na\u00efve, r\u00e9sum\u00e9, Stra\u00dfe, \u00e0 la carte, e\u0301 combining, o\u0308 too, \u0130stanbul, \u01c5.
Emoji: \U0001f600 \U0001f44d\U0001f3fd \U0001f469\u200d\U0001f4bb \U0001f30a\U0001f6a3 \u2764\ufe0f \U0001f1fa\U0001f1f3.
Whitespace:\ttab\t\tdouble tab,  two spaces,   three,\u00a0no-break,\u3000ideographic.
Windows line\r\nends\r\n\r\nand blank lines.


Trailing spaces \x20\x20
\tindented with a tab
        indented with eight spaces
            twelve spaces\t\t
                sixteen spaces
\t\t\ttabs \n \n\n\n  \n\t\n\u3000\u3000\u00a0\u00a0 end
"""

NAMED_SPECIALS = [
    "[START]",
    "[STOP]",
    "<|end_of_turn|>",
    "<|user|>",
    "<|assistant|>",
    "<|system|>",
    "<|tool|>",
    "[header_start]",
    "[header_end]",
    "[DONE]",
    "<|image_start|>",
    "<|image|>",
    "<|image_end|>",
    "<plain_angle>",
    "[MISSING]",
    "[FILL]",
]
SPECIALS = 256


def specials() -> list[str]:
    names = NAMED_SPECIALS + [f"<|slot_{n}|>" for n in range(SPECIALS - len(NAMED_SPECIALS))]
    # tiktoken's special-token match order is unspecified when one name is a
    # prefix of another, so rtok refuses that from tiktoken.model.
    assert not any(a != b and b.startswith(a) for a in names for b in names)
    return names


def ranks(pre_tokenizer: pre_tokenizers.PreTokenizer) -> list[bytes]:
    """The tiktoken vocabulary, in rank order."""
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizer
    trainer = trainers.BpeTrainer(
        vocab_size=256 + MERGES,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tokenizer.train_from_iterator([CORPUS], trainer)
    merges = json.loads(tokenizer.to_str())["model"]["merges"]
    assert len(merges) == MERGES, f"the corpus gave {len(merges)} merges, not {MERGES}"
    to_byte = {char: byte for byte, char in bytes_to_unicode().items()}
    out = [bytes([b]) for b in bytes_to_unicode()]
    for left, right in merges:
        out.append(bytes(to_byte[char] for char in left + right))
    assert len(set(out)) == len(out)
    return out


def main() -> None:
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    source, out = Path(sys.argv[1]), Path(sys.argv[2])
    # tiktoken would cache the vocabulary file by its path.
    os.environ["TIKTOKEN_CACHE_DIR"] = ""
    real_path = source / "kimi" / "tokenizer.json"
    real = json.loads(real_path.read_text())
    (split,) = [p for p in real["pre_tokenizer"]["pretokenizers"] if p["type"] == "Split"]
    pattern = split["pattern"]["Regex"]
    vocabulary = ranks(Tokenizer.from_file(str(real_path)).pre_tokenizer)
    with tempfile.TemporaryDirectory() as tmp:
        model = Path(tmp) / "tiktoken.model"
        model.write_text(
            "".join(
                f"{base64.b64encode(token).decode()} {rank}\n"
                for rank, token in enumerate(vocabulary)
            )
        )
        converted = Path(tmp) / "tokenizer.json"
        TikTokenConverter(
            vocab_file=str(model),
            pattern=pattern,
            add_prefix_space=False,
            extra_special_tokens=specials(),
        ).converted().save(str(converted))
        synthetic = json.loads(converted.read_text())

    # Everything but the vocabulary, the merges and the special-token names is
    # the real file's.
    def pipeline(tokenizer: dict) -> dict:
        model = {k: v for k, v in tokenizer["model"].items() if k not in ("vocab", "merges")}
        added = [
            {k: v for k, v in token.items() if k not in ("id", "content")}
            for token in tokenizer["added_tokens"]
        ]
        rest = {k: v for k, v in tokenizer.items() if k not in ("model", "added_tokens")}
        return {"model": model, "added": added, "rest": rest}

    assert pipeline(synthetic) == pipeline(real), "the synthetic pipeline differs from the real one"
    vocab_size = len(synthetic["model"]["vocab"])
    assert [t["id"] for t in synthetic["added_tokens"]] == list(
        range(vocab_size, vocab_size + SPECIALS)
    )

    out.mkdir(parents=True, exist_ok=True)
    path = out / "kimi.json"
    path.write_text(json.dumps(synthetic, ensure_ascii=False, separators=(",", ":")))
    print(  # noqa: T201
        f"{path}: {vocab_size} vocab, {len(synthetic['model']['merges'])} merges, "
        f"{len(synthetic['added_tokens'])} special tokens, {path.stat().st_size} bytes"
    )


if __name__ == "__main__":
    main()
