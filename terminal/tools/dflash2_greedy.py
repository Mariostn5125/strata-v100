"""Check Qwen4 GGUF DFlash2 against a saved, undrafted --serve run.

Use one engine per invocation. Give the same target, tokenizer and prompts to both.
The plain config needs --spec 2 for --serve, no --mtp and no --draft.
"""

import argparse
import json
import os
from pathlib import Path
import subprocess

from strata_tokenizer import Tokenizer


PROMPTS = {
    "code": "Write a complete Python module that implements an LRU cache with TTL expiry, thread safety, and a decorator interface. Include docstrings and unit tests.",
    "story": "Continue this story in vivid prose, at least 500 words. Lena pushed open the door of the abandoned lighthouse. The wind followed her in, carrying salt and something older.",
    "think": "A train leaves at 9:40 and travels 180 km at 72 km/h, then waits 25 minutes, then travels 95 km at 57 km/h. A second train leaves the same station at 10:15 on the same route at a constant 80 km/h with no stops. Explain step by step whether and where the second train overtakes the first.",
    "sql": "Design a PostgreSQL schema for a lending library. Include migration SQL, sample data and ten queries, with a paragraph explaining each query.",
    "science": "Write a 700-word science article for a curious teenager explaining how tides work, with examples and an experiment.",
}


def inputs(folder):
    def read(name):
        return json.loads((folder / name).read_text(encoding="utf-8"))

    cfg = read("tokenizer.json")
    vocab = read("vocab.json")
    tokens = [None] * len(vocab)
    for token, index in vocab.items():
        tokens[index] = token
    tok = Tokenizer(tokens, (folder / "merges.txt").read_text(encoding="utf-8").split("\n"),
                    read("token_type.json"), cfg["pre"], cfg.get("special_ids"), normalizer=cfg.get("normalizer"))
    for name, prompt in PROMPTS.items():
        text = f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>"
        yield name, tok.encode(text if name == "think" else text + "</think>", parse_special=True)


def lines(proc):
    for line in proc.stdout:
        if line.startswith("ERR"):
            raise RuntimeError(line.strip())
        yield line.split()
    raise RuntimeError(f"Engine stopped before completing the request (exit {proc.poll()})")


def run(cfg, prompts, draft, launch_settings=False):
    args = cfg["args"]
    if "--mtp" in args or ("--draft" in args) != draft or "--spec" not in args:
        raise ValueError("Expected plain --spec without MTP, or --draft dflash2 when comparing")
    if draft and (args[args.index("--draft") + 1] != "dflash2" or
                  args[args.index("--draft-fallback") + 1] != "none"):
        raise ValueError("Use --draft dflash2 --draft-fallback none")
    cmd = [cfg["exe"], "--serve", *args]
    if not draft or not launch_settings:
        cmd.extend(["--suffix-draft", "0", "--lookup-chain", "0"])
    if not launch_settings:
        cmd.extend(["--prompt-cache", "0", "--conversation-cache-mib", "0", "--deterministic"])
    with subprocess.Popen(cmd, cwd=cfg.get("cwd"), env={**os.environ, **cfg.get("env", {})},
                          text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        try:
            rows = lines(proc)
            next(row for row in rows if row[:1] == ["READY"])
            for name, ids in prompts:
                print("GEN 256 temperature=0 ckpt=0", ",".join(map(str, ids)), file=proc.stdin, flush=True)
                output = []
                for row in rows:
                    if row[:1] == ["T"]:
                        output.append(int(row[1]))
                    if row[:1] == ["DONE"]:
                        break
                accepted, offered = map(int, row[6:8])
                if len(output) != 256 or row[1] != "256" or row[5] != "length" or bool(offered) != draft:
                    raise RuntimeError(f"{name} produced {len(output)} tokens, {row}")
                yield name, dict(prompt=ids, output=output, accepted=accepted, offered=offered)
            print("QUIT", file=proc.stdin, flush=True)
            if proc.wait(timeout=30):
                raise RuntimeError(f"Engine exited with {proc.returncode}")
        finally:
            if proc.poll() is None:
                proc.kill()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--launch-settings", action="store_true",
                        help="Use normal scheduling, cache and draft lookup settings. Plain runs still disable lookup.")
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    reference = json.loads(args.reference.read_text()) if args.reference else None
    results = {}
    failed = False
    for name, result in run(cfg, list(inputs(Path(cfg["tokenizer"]))), reference is not None, args.launch_settings):
        results[name] = result
        verdict = "reference"
        if reference is not None:
            ref = reference[name]
            if result["prompt"] != ref["prompt"] or len(ref["output"]) != 256 or ref["offered"]:
                raise ValueError(f"{name} has an incompatible reference")
            mismatch = next((i for i, (a, b) in enumerate(zip(ref["output"], result["output"])) if a != b), None)
            failed |= mismatch is not None
            verdict = "identical" if mismatch is None else f"first difference at index {mismatch}"
        print(name, verdict, result["accepted"], "of", result["offered"], flush=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n")
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
