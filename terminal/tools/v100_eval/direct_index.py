"""Create a private v1.4 reference index directly from the unsplit expert tensors.

The dense conversion and tokenizer are shared with the tested Strata pack.
The new directory contains symlinks and a small index, with no weight copies.
"""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from gguf_reader import GGUFFile


def create(first, ple, pack, dest):
    if not first.name.endswith("-00001-of-00002.gguf"):
        raise ValueError("expected first v1.4 shard")
    g = GGUFFile(first)
    tensors = {t.name: t for t in g.tensors}
    rows = ["# strata native experts v7: original direct offsets"]
    offset = 0
    for i in range(40):
        triple = [tensors[f"blk.{i}.ffn_{role}_exps.weight"] for role in ("gate", "up", "down")]
        sizes = [t.expected_bytes() for t in triple]
        if any(t.shape[-1] != 256 or n % 256 for t, n in zip(triple, sizes)):
            raise ValueError(f"invalid expert count at block {i}")
        fields = [i, *(t.type_id for t in triple), offset, sum(sizes) // 256,
                  *(g.data_start + t.offset for t in triple)]
        rows.append(" ".join(map(str, fields)))
        offset += sum(sizes)
    if offset != 19633537024:
        raise ValueError(f"unexpected expert byte count for original v1.4: {offset}")
    links = {first.name: first, first.name.replace("-00001-of-", "-00002-of-"): ple}
    for name in ("compat-bf16.json", "conversions.json", "dense.bin", "index.txt", "tokenizer"):
        links[name] = pack / name
    links = {name: path.resolve(strict=True) for name, path in links.items()}
    dest.mkdir()
    for name, path in links.items():
        (dest / name).symlink_to(path)
    (dest / "native_experts.txt").write_text("\n".join(rows) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("first", "ple", "pack", "dest"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    create(args.first, args.ple, args.pack, args.dest)
