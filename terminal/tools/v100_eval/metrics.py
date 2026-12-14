"""Summarize paired distribution and roleplay logs without a GPU."""
import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
import statistics


def quality(path):
    groups = defaultdict(list)
    with path.open() as f:
        for row in csv.DictReader(f):
            groups[row["text"]].append(row)
    control = set(groups) == {"replay"}
    if not control and set(groups) != {"story.txt", "rp.txt", "code.txt", "reasoning.txt"}:
        raise ValueError(f"{path} has unexpected inputs")
    count = 64 if control else 1280
    for name, rows in groups.items():
        if [int(r["pos"]) for r in rows] != list(range(257, 257 + count)):
            raise ValueError(f"{name} has missing or unordered rows")
    if not control:
        groups["pooled"] = [r for g in groups.values() for r in g]
    result = {}
    for name, rows in groups.items():
        kls = [float(r["kl"]) for r in rows]
        same = sum(r["base_top"] == r["other_top"] for r in rows)
        p, q = (math.exp(statistics.fmean(float(r[key]) for r in rows))
                for key in ["base_nll", "other_nll"])
        if not (all(math.isfinite(x) and x >= -1e-9 for x in kls) and 1 <= p < math.inf and 1 <= q < math.inf):
            raise ValueError("invalid distribution scores")
        result[name] = dict(n=len(rows), kl=statistics.fmean(kls),
                            p99=statistics.quantiles(kls, n=100, method="inclusive")[98],
                            max_kl=max(kls), same=same, agreement=same / len(rows),
                            ppl_original=p, ppl_uniform=q, delta=q-p, relative=q/p-1)
    return result


def rp(paths):
    reference = {}
    scores = []
    for path in paths:
        doc = json.loads(path.read_text())
        cold, *calls = doc["records"]
        size = doc["size"]
        if doc["mode"] == "plain":
            if cold["offered"] or calls:
                raise ValueError("drafts in plain run")
            reference[size] = cold
            continue
        if [r["branch"] for r in calls] != ["help", "danger", "run"]:
            raise ValueError(f"incomplete samples in {path}")
        scores.append((doc, cold, calls))
    results = {}
    prompts = {}
    for doc, cold, calls in scores:
        size = doc["size"]
        match = None
        if size in reference:
            plain = reference[size]
            if plain["sha256"] != cold["sha256"]:
                raise ValueError("different greedy prompts")
            match = cold["ids"] == plain["ids"]
        for r in [cold, *calls]:
            if r["prompt"] != size or prompts.setdefault((size, r["branch"]), r["sha256"]) != r["sha256"]:
                raise ValueError("different test prompts")
        def total(key):
            return sum(r[key] for r in calls)
        accepted, offered = total("model_accepted"), total("model_offered")
        results[doc["label"]] = dict(size=size, mode=doc["mode"], greedy=match,
                                   greedy_length=cold["generated"], prefill_s=cold["prefill_ms"]/1000,
                                   tokens=total("generated"), tps=1000*total("generated")/total("decode_ms"),
                                   samples=[r["tps"] for r in calls], reused=[r["reused"] for r in calls],
                                   accepted=accepted, offered=offered, acceptance=accepted/offered,
                                   all_accepted=total("accepted"), all_offered=total("offered"),
                                   os_read_mb=sum(r.get("os_read_mb", 0.0) for r in calls))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path)
    args = parser.parse_args()
    if args.files[0].suffix == ".csv":
        result = {p.stem: quality(p) for p in args.files}
    else:
        result = rp(args.files)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
