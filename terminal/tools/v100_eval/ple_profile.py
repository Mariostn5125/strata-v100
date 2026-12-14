"""Rank PLE row IDs for the sm_70 single-slot mmap trial. CPU only.

Supply plain UTF-8 calibration texts. The first equal-length prefix of each
text gets equal weight. The rest breaks ties among previously unseen rows.
Requires numpy and the tokenizer and GGUF utilities in terminal/tools.
"""
import argparse
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from gguf_reader import GGUFFile
from inputs import tokenizer


def row_ids(tokens, metadata):
    """Match kernels::ngram_rows for single continuous Qwen4 sequences."""
    prefix = "qwen4exp.ple."
    mult, vocab, offset = (np.asarray(metadata[prefix + key], dtype=np.uint64)
                           for key in ("layer_multipliers", "head_vocab_sizes", "head_offsets"))
    eos = metadata[prefix + "eos_token_id"]
    if (len(mult), len(vocab), len(offset), eos) != (3, 16, 16, 248044):
        raise ValueError("unexpected Qwen4 PLE geometry")
    if np.any(vocab == 0) or np.any(offset + vocab > 2**32):
        raise ValueError("invalid row bounds")
    t = np.asarray([eos, eos, *tokens], dtype=np.uint64)
    bigram = t[2:] * mult[0] ^ t[1:-1] * mult[1]
    prev2 = np.where(t[1:-1] == eos, np.uint64(eos), t[:-2])
    trigram = bigram ^ prev2 * mult[2]
    return np.concatenate([((x % vocab[i]) + offset[i]).astype(np.uint32)
                           for i, x in enumerate([bigram] * 8 + [trigram] * 8)])


def ranked(texts, metadata, size):
    n = min(map(len, texts))
    if n == 0:
        raise ValueError("empty calibration text")
    top = np.empty(0, dtype=np.uint32)
    for parts in ([t[:n] for t in texts], [t[n:] for t in texts]):
        values, counts = np.unique(np.concatenate([row_ids(t, metadata) for t in parts]), return_counts=True)
        if top.size:
            select = ~np.isin(values, top)
            values, counts = values[select], counts[select]
        # np.unique returns ascending indices. Keep that order for equal counts.
        top = np.concatenate((top, values[np.argsort(-counts, kind="stable")][:size - len(top)]))
        if len(top) == size:
            return top
    raise ValueError(f"only {len(top)} distinct rows, need {size}. Add calibration text")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trunk", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mib", type=int, choices=(256, 512, 1024), default=1024)
    parser.add_argument("texts", type=Path, nargs="+")
    args = parser.parse_args()
    meta = GGUFFile(args.trunk).metadata
    if meta["qwen4exp.embedding_length"] != 2048:
        parser.error("this tool targets the 2048-channel v1.4 pack")
    tok = tokenizer(args.tokenizer)
    inputs = [tok.encode(p.read_text(encoding="utf-8"), parse_special=True) for p in args.texts]
    ids = ranked(inputs, meta, (args.mib << 20) // (128 * 4))
    with args.output.open("xb") as f:
        ids.astype("<u4", copy=False).tofile(f)
    print(f"{len(ids)} ordered row IDs written to {args.output}")


if __name__ == "__main__":
    main()
