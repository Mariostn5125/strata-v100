"""Verify the v1.4 pack index and byte-compare the unchanged experts."""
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
    trunk = GGUFFile(args.pack / 'trunk40.gguf')
    source, target = ({t.name: t for t in f.tensors} for f in (original, trunk))
    if any(v != trunk.metadata.get(k) for k, v in original.metadata.items() if k.startswith('tokenizer.')):
        raise ValueError('tokenizer mismatch')
    changed, unchanged = [], []
    path = args.pack / 'pack-trunk40/native_experts.txt'
    lines = path.read_text().splitlines()
    mixed = lines[0].startswith('# strata native experts v7:')
    end = 0
    count = 0
    for line in lines:
        if line.startswith('#') or not line.strip():
            continue
        fields = list(map(int, line.split()))
        if not mixed:
            fields.insert(2, fields[1])
        layer, gate, up, down, start, blob, *offsets = fields
        if start != end or layer != count or len(offsets) != 3:
            raise ValueError(line)
        end += 256 * blob
        count += 1
        size = 0
        for role, ty, offset in zip(('gate', 'up', 'down'), (gate, up, down), offsets):
            key = f'blk.{layer}.ffn_{role}_exps.weight'
            a, b = source[key], target[key]
            if a.shape != b.shape or b.type_id != ty or (not mixed and ty != 12) or trunk.data_start + b.offset != offset:
                raise ValueError(key)
            size += b.expected_bytes()
            (unchanged if a.type_name == b.type_name else changed).append(key)
        if size != 256 * blob:
            raise ValueError(line)
    if count != 40 or (len(set(unchanged)), len(set(changed))) != ((120, 0) if mixed else (100, 20)):
        raise ValueError("unexpected number of changed tensors")
    print("Index and shapes match, changed tensors:", [(k, source[k].type_name) for k in changed], flush=True)
    total = 0
    with original.path.open('rb') as f, trunk.path.open('rb') as g:
        for i, k in enumerate(unchanged):
            n = source[k].expected_bytes()
            a = original.data_start + source[k].offset
            b = trunk.data_start + target[k].offset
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
