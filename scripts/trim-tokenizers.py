#!/usr/bin/env python3
"""Write rtok's unit-test tokenizers: each model's real tokenizer.json with
its vocabulary cut to the first merges.

A BPE merge only joins tokens that earlier merges, or the byte alphabet,
produced. So the first N merges, the 256 byte tokens and the tokens those
merges make form a complete tokenizer. Token ids are renumbered densely, as
HF requires of added tokens. Everything else in the file stays as it is: the
normalizer, pre-tokenizer, added tokens, post-processor and decoder. rtok and
HF tokenizers must agree on it exactly as on the full file, and it is small
enough to keep in git.

usage: trim-tokenizers.py <dir from fetch-tokenizers.sh> <out dir> [merges]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

MODELS = ("glm", "dsv", "qwen4", "qwen38")


def byte_level_alphabet() -> set[str]:
    """GPT-2 ``bytes_to_unicode``: the 256 characters ByteLevel maps bytes to."""
    printable = [
        *range(ord("!"), ord("~") + 1),
        *range(0xA1, 0xAC + 1),
        *range(0xAE, 0xFF + 1),
    ]
    shifted = [b for b in range(256) if b not in printable]
    return {chr(b) for b in printable} | {chr(256 + n) for n in range(len(shifted))}


def merge_parts(merge: str | list[str]) -> tuple[str, str]:
    if isinstance(merge, str):
        left, right = merge.split(" ", 1)
        return left, right
    return merge[0], merge[1]


def trim(tokenizer: dict, merges: int) -> dict:
    model = tokenizer["model"]
    vocab: dict[str, int] = model["vocab"]
    added = {token["content"] for token in tokenizer["added_tokens"]}
    # The byte alphabet, entries named by added tokens, and entries that are
    # not ByteLevel strings at all (DeepSeek's three specials).
    alphabet = byte_level_alphabet()
    keep = {
        token
        for token in vocab
        if len(token) == 1 or token in added or not set(token) <= alphabet
    }
    kept_merges = []
    for merge in model["merges"][:merges]:
        left, right = merge_parts(merge)
        if left in keep and right in keep:
            keep.add(left + right)
            kept_merges.append(merge)
    # HF numbers added tokens that are not in the vocabulary from the
    # vocabulary's size up, in order, so both renumber densely.
    kept = sorted((old, token) for token, old in vocab.items() if token in keep)
    new_id = {old: n for n, (old, _) in enumerate(kept)}
    model["vocab"] = {token: new_id[old] for old, token in kept}
    model["merges"] = kept_merges
    next_id = len(kept)
    for token in sorted(tokenizer["added_tokens"], key=lambda token: token["id"]):
        if token["id"] not in new_id:
            new_id[token["id"]] = next_id
            next_id += 1
        token["id"] = new_id[token["id"]]
    return tokenizer


DEFAULT_MERGES = 3000


def main() -> None:
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    source, out, *rest = sys.argv[1:]
    source, out = Path(source), Path(out)
    merges = int(rest[0]) if rest else DEFAULT_MERGES
    out.mkdir(parents=True, exist_ok=True)
    for name in MODELS:
        tokenizer = json.loads((source / name / "tokenizer.json").read_text())
        trimmed = trim(tokenizer, merges)
        path = out / f"{name}.json"
        path.write_text(json.dumps(trimmed, ensure_ascii=False, separators=(",", ":")))
        print(  # noqa: T201
            f"{path}: {len(trimmed['model']['vocab'])} vocab, "
            f"{len(trimmed['model']['merges'])} merges, "
            f"{path.stat().st_size} bytes"
        )


if __name__ == "__main__":
    main()
