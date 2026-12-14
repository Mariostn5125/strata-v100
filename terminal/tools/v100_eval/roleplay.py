"""Run one guarded Strata --serve process on a fixed-length roleplay chat."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from dflash2_greedy import lines

SAMPLES = [('wait', 0, 256, 200), ('help', 0.6, 512, 201),
           ('danger', 0.6, 512, 202), ('run', 0.6, 512, 203)]


def annotate(records, log, mode):
    if mode == "df" and "DFlash2 drafter on" not in log:
        raise RuntimeError("DFlash2 startup was not confirmed")
    index = -1
    for line in log.splitlines():
        counts = re.search(r"strata serve: prompt (\d+) tokens = (\d+) reused .*?(\d+) generated in .*?"
                           r"drafts accepted (\d+) of (\d+)", line)
        if counts:
            index += 1
            r = records[index]
            expected = (r["prompt"], r["reused"], r["generated"], r["accepted"], r["offered"])
            if tuple(map(int, counts.groups())) != expected:
                raise RuntimeError(f"mismatched counters {line}, expected {expected}")
        s = re.search(r"suffix drafts: (\d+) windows, (\d+) of (\d+) drafts accepted", line)
        if s and index >= 0:
            r = records[index]
            r["suffix_windows"], r["suffix_accepted"], r["suffix_offered"] = map(int, s.groups())
        io = re.search(r"OS read ([\d.]+) MB from storage \((\d+) major faults", line)
        if io and index >= 0:
            records[index].update(os_read_mb=float(io[1]), major_faults=int(io[2]))
    if index + 1 != len(records) and mode != "plain":
        raise RuntimeError(f"only {index + 1} prompt lines for {len(records)} calls")
    for r in records:
        a = r['accepted'] - r['suffix_accepted']
        o = r['offered'] - r['suffix_offered']
        if not (0 <= a <= o and (o > 0) == (mode != "plain")):
            raise RuntimeError(f"bad {mode} draft counters {a} / {o}")
        r.update(model_accepted=a, model_offered=o)


def generate(proc, history, size, mode):
    rows = lines(proc)
    next(r for r in rows if r[:1] == ["READY"])
    # All requests cross the same prefill boundary. Replay the final 2048
    # tokens to populate the full drafter ring on every new branch.
    pin = size - 2048
    for key, temp, limit, seed in SAMPLES:
        ids = history['prefix'] + history['endings'][key]
        if len(ids) != size:
            raise ValueError(f"{len(ids)} prompt tokens, expected {size}")
        csv = ",".join(map(str, ids))
        request = (f"GEN {limit} temperature={temp} top_p=0.95 top_k=20 seed={seed} "
                   f"ckpt=1 pin={pin} {csv}")
        print(request, file=proc.stdin, flush=True)
        tokens = []
        for r in rows:
            if r[:1] == ["T"]:
                tokens.append(int(r[1]))
            if r[:1] == ["DONE"]:
                break
        n, prompt = map(int, r[1:3])
        ms = float(r[4])
        if n != len(tokens) or n == 0 or prompt != size or ms <= 0 or r[5] not in ("length", "stop", "eos"):
            raise RuntimeError(f"bad response for {key} {r}")
        record = dict(branch=key, temperature=temp, seed=seed, limit=limit, prompt=prompt,
                      sha256=hashlib.sha256(csv.encode()).hexdigest(), generated=n, ids=tokens,
                      prefill_ms=float(r[3]), decode_ms=ms, tps=n * 1000 / ms, end=r[5],
                      accepted=int(r[6]), offered=int(r[7]), reused=int(r[8]),
                      suffix_windows=0, suffix_accepted=0, suffix_offered=0, done=" ".join(r))
        print(key, " ".join(r), flush=True)
        yield record
        if mode == 'plain':
            break
    print("QUIT", file=proc.stdin, flush=True)
    if proc.wait(timeout=45):
        raise RuntimeError(f"engine exited with {proc.returncode}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("history", type=Path)
    parser.add_argument("size", type=int)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    history = json.loads(args.history.read_text())
    opts = cfg["args"]
    mode = "mtp" if "--mtp" in opts else "df" if "--draft" in opts else "plain"
    if mode == "df" and (opts[opts.index("--draft") + 1] != "dflash2"
                         or opts[opts.index("--draft-fallback") + 1] != "none"):
        raise ValueError("use explicit DFlash2 with no fallback")
    log = args.output.with_suffix(".engine.log")
    with log.open("w") as err, subprocess.Popen(
            [cfg["exe"], "--serve", *opts], cwd=cfg["cwd"], env={**os.environ, **cfg["env"]},
            text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err) as proc:
        try:
            records = list(generate(proc, history, args.size, mode))
        finally:
            if proc.poll() is None:
                proc.kill()
    content = log.read_text(errors="replace")
    snapshot = dict(mode=mode, label=args.config.stem, size=args.size, pairs=history['pairs'],
                    args=opts, records=records)
    try:
        annotate(records, content, mode)
    finally:
        args.output.write_text(json.dumps(snapshot, indent=2) + "\n")
    for r in records:
        print(r['branch'], f"{r['tps']:.1f} tok/s", r['model_accepted'], "of", r['model_offered'])


if __name__ == "__main__":
    main()
