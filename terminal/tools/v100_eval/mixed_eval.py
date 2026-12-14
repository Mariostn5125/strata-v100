"""Paired v1.4 probes using identical token IDs across Strata and llama.cpp.

Prepare the cases once. Run the llama.cpp "probe" and "overlay" arms with
compare.cpp and each Strata arm separately under the device guard. The
summary reads only the resulting files and never initializes CUDA.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from dflash2_greedy import inputs, lines
from inputs import tokenizer

VOCAB = 248320


def prepare(folder, source, tok_dir):
    cases = [(name, 16, ids) for name, ids in inputs(tok_dir)]
    tok = tokenizer(tok_dir)
    for name in ("story", "rp", "code", "reasoning"):
        text = (source / (name + ".txt")).read_text()
        ids = tok.encode(text, parse_special=True)
        for length in (32, 48, 64, 80, 96, 128, 160, 192, 224, 256, 288, 320, 384, 512, 768, 1024):
            assert len(ids) >= length
            cases.append((f"{name}-{length}", 1, ids[:length]))
    (folder / "cases.json").write_text(json.dumps(cases))
    with (folder / "prompts.txt").open("w") as f:
        for _, n, ids in cases:
            print(n, *ids, file=f)


def run(folder, config):
    cfg = json.loads(config.read_text())
    cases = json.loads((folder / "cases.json").read_text())
    cmd = [cfg["exe"], "--serve", *cfg["args"], "--prompt-cache", "0",
           "--conversation-cache-mib", "0", "--suffix-draft", "0", "--lookup-chain", "0"]
    dest = folder / config.stem
    env = {**os.environ, **cfg["env"], "STRATA_DUMP_FIRST_LOGITS": str(dest)}
    with subprocess.Popen(cmd, cwd=cfg["cwd"], env=env, text=True,
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        try:
            rows = lines(proc)
            next(r for r in rows if r[:1] == ["READY"])
            with dest.with_suffix(".bin").open("wb") as raw, dest.with_suffix(".ids").open("w") as tokens:
                for i, (name, n, ids) in enumerate(cases):
                    row_path = Path(str(dest) + f".{i}")
                    row_path.unlink(missing_ok=True)
                    print(f"GEN {n} temperature=0 ckpt=0", ",".join(map(str, ids)), file=proc.stdin, flush=True)
                    generated = []
                    for row in rows:
                        if row[:1] == ["T"]:
                            generated.append(int(row[1]))
                        if row[:1] == ["DONE"]:
                            break
                    if len(generated) != n or int(row[2]) != len(ids) or int(row[8]):
                        raise ValueError(f"{name} incomplete or reused: {row}")
                    logits = np.fromfile(row_path, "<f4")
                    if len(logits) != VOCAB or logits.argmax() != generated[0]:
                        raise ValueError(f"{name} dump disagrees with greedy token")
                    row_path.unlink()
                    logits.tofile(raw)
                    print(*generated, file=tokens, flush=True)
                    print(name, generated[0], row[3], flush=True)
            print("QUIT", file=proc.stdin, flush=True)
            if proc.wait(timeout=45):
                raise RuntimeError(f"server exited with {proc.returncode}")
        finally:
            if proc.poll() is None:
                proc.kill()


def summarize(folder, original, candidate):
    cases = json.loads((folder / "cases.json").read_text())

    def read(label):
        ids = [list(map(int, row.split())) for row in (folder / (label + ".ids")).read_text().splitlines()]
        logits = np.memmap(folder / (label + ".bin"), mode="r", dtype="<f4").reshape(len(cases), VOCAB)
        if [len(row) for row in ids] != [count for _, count, _ in cases]:
            raise ValueError("unexpected greedy lengths")
        return logits, ids

    def logp(x):
        z = x.astype(np.float64) - x.max()
        return z - np.log(np.exp(z).sum())

    p, a = read(original)
    q, b = read(candidate)
    rows = []
    for i, (name, n, _) in enumerate(cases):
        lp, lq = logp(p[i]), logp(q[i])
        if not (np.isfinite(lp).all() and np.isfinite(lq).all()
                and a[i][0] == lp.argmax() and b[i][0] == lq.argmax()):
            raise ValueError(f"invalid logits: {name}")
        kl = float((np.exp(lp) * (lp-lq)).sum())
        prefix = next((j for j in range(n) if a[i][j] != b[i][j]), n)
        rows.append(dict(name=name, kl=kl, same=prefix > 0, prefix=prefix, n=n,
                         ref=a[i][0], test=b[i][0], exact=bool(np.array_equal(p[i], q[i]))))

    def stats(rr):
        ks = [r["kl"] for r in rr]
        return dict(n=len(rr), same=sum(r["same"] for r in rr), exact=sum(r["exact"] for r in rr),
                    mean=float(np.mean(ks)), p99=float(np.percentile(ks, 99)), maximum=max(ks))

    report = {"all": stats(rows), "chat": stats(rows[:5]), "rows": rows}
    for name in ("story", "rp", "code", "reasoning"):
        report[name] = stats([r for r in rows if r["name"].startswith(name + "-")])
    path = folder / f"{original}-{candidate}.metrics.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(original, candidate, report["all"], "chat greedy prefixes", [r["prefix"] for r in rows[:5]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    sub = parser.add_subparsers(dest="mode", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("source", type=Path)
    prep.add_argument("tokenizer", type=Path)
    sub.add_parser("run").add_argument("config", type=Path)
    metrics = sub.add_parser("compare")
    metrics.add_argument("original")
    metrics.add_argument("candidate")
    args = parser.parse_args()
    if args.mode == "prepare":
        prepare(args.folder, args.source, args.tokenizer)
    elif args.mode == "run":
        run(args.folder, args.config)
    else:
        summarize(args.folder, args.original, args.candidate)
