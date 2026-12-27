"""Engram hash controls as little-endian I32[V], I64[L,M] and I64[L,(M-1)*H]."""

from __future__ import annotations

import numpy as np


def compressed_token_map(tokenizer_json: bytes) -> tuple[np.ndarray, int]:
    from tokenizers import Regex, Tokenizer, normalizers

    backend = Tokenizer.from_str(tokenizer_json.decode("utf-8"))
    # Protect the standalone space during trimming. Invalid UTF-8 fragments
    # use their raw byte token, never the common replacement character.
    sentinel = "\ue000"
    normalize = normalizers.Sequence(
        [
            normalizers.NFKC(),
            normalizers.NFD(),
            normalizers.StripAccents(),
            normalizers.Lowercase(),
            normalizers.Replace(Regex(r"[ \t\r\n]+"), " "),
            normalizers.Replace(Regex("^ $"), sentinel),
            normalizers.Strip(),
            normalizers.Replace(sentinel, " "),
        ]
    )
    ids = {}
    lookup = np.empty(backend.get_vocab_size(), dtype="<i4")
    for token in range(len(lookup)):
        text = backend.decode([token], skip_special_tokens=False)
        if "\ufffd" in text:
            key = backend.id_to_token(token)
        else:
            key = normalize.normalize_str(text) or text
        lookup[token] = ids.setdefault(key, len(ids))
    return lookup, len(ids)


def bake_engram_resources(config: dict, tokenizer_json: bytes) -> dict[str, bytes]:
    from sympy import nextprime

    lookup, size = compressed_token_map(tokenizer_json)
    if len(lookup) != config["vocab_size"] or size != config["engram_compressed_vocab_size"]:
        raise ValueError(f"Engram tokenizer domain mismatch: {len(lookup)} -> {size}")
    layers = config["engram_layer_ids"]
    order = config["engram_max_ngram_size"]
    heads = config["engram_n_heads"]
    bound = max(1, np.iinfo(np.int64).max // size // 2)
    multipliers = np.empty((len(layers), order), dtype="<i8")
    for i, layer in enumerate(layers):
        rng = np.random.default_rng(10007 * layer)
        multipliers[i] = 2 * rng.integers(0, bound, size=order, dtype=np.int64) + 1

    # Every new head takes the smallest unused prime, across layer boundaries.
    primes = np.empty((len(layers), (order - 1) * heads), dtype="<i8")
    current = config["engram_vocab_size"] - 1
    for i in range(primes.size):
        current = nextprime(current)
        primes.flat[i] = current
    if primes.sum(axis=1).tolist() != config["engram_num_embeddings"]:
        raise ValueError("Engram bucket counts differ from embedding table heights")
    return {
        "compressed_token_map": lookup.tobytes(),
        "engram_multipliers": multipliers.tobytes(),
        "engram_primes": primes.tobytes(),
    }
