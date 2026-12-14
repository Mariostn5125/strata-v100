"""Verify the uniform pack's index and byte-compare the unchanged Q4_K experts."""
import argparse
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from gguf_reader import GGUFFile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('original', type=Path)
    parser.add_argument('pack', type=Path)
    parser.add_argument('--mib-per-sec', type=float, default=16.0)
    args = parser.parse_args()
    original = GGUFFile(args.original)
    uniform = GGUFFile(args.pack / 'trunk40.gguf')
    source, target = ({t.name: t for t in f.tensors} for f in (original, uniform))
    if any(v != uniform.metadata.get(k) for k, v in original.metadata.items() if k.startswith('tokenizer.')):
        raise ValueError('tokenizer mismatch')
    changed, unchanged = [], []
    path = args.pack / 'pack-trunk40/native_experts.txt'
    for line in path.read_text().splitlines():
        if line.startswith('#') or not line.strip():
            continue
        layer, gu, down, _, _, *offsets = map(int, line.split())
        if (gu, down) != (12, 12) or len(offsets) != 3:
            raise ValueError(line)
        for role, offset in zip(('gate', 'up', 'down'), offsets):
            key = f'blk.{layer}.ffn_{role}_exps.weight'
            a, b = source[key], target[key]
            if a.shape != b.shape or b.type_name != 'Q4_K' or uniform.data_start + b.offset != offset:
                raise ValueError(key)
            (unchanged if a.type_name == b.type_name else changed).append(key)
    if len(set(unchanged)) != 100 or len(set(changed)) != 20:
        raise ValueError("unexpected number of changed tensors")
    print("Index and shapes match, changed tensors:", [(k, source[k].type_name) for k in changed], flush=True)
    total = 0
    with original.path.open('rb') as f, uniform.path.open('rb') as g:
        for i, k in enumerate(unchanged):
            n = source[k].expected_bytes()
            a = original.data_start + source[k].offset
            b = uniform.data_start + target[k].offset
            chunk = 1 << 20
            for pos in range(0, n, chunk):
                started = time.monotonic()
                size = min(chunk, n - pos)
                x = os.pread(f.fileno(), size, a + pos)
                if len(x) != size or x != os.pread(g.fileno(), size, b + pos):
                    raise ValueError(f"{k} differs in chunk at {pos}")
                total += size
                if args.mib_per_sec > 0:
                    time.sleep(max(0, 2 * size / (chunk * args.mib_per_sec) - (time.monotonic() - started)))
            if (i + 1) % 10 == 0:
                print(i + 1, 'byte-identical;', total, 'bytes per file', flush=True)


if __name__ == '__main__':
    main()
