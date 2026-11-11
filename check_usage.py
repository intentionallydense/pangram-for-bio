#!/usr/bin/env python3
"""Audit: were models used in non-optimal / unrealistic regimes?
Per model: EOS vs truncation caps, conditioning design, within-context
near-duplication (ProtMamba), wild-type regurgitation (IF models)."""
import re
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

def parse(path):
    h, ch = None, []
    for line in open(path):
        line = line.rstrip("\n")
        if line.startswith(">"):
            if h: yield h, "".join(ch)
            h, ch = line[1:], []
        else: ch.append(line.strip())
    if h: yield h, "".join(ch)

def kv(h):
    return dict(re.findall(r"(\w+)=([\w.<>|,-]+)", h))

def load(name):
    return list(parse(Path("sequences") / f"{name}.fasta"))

print("== A. EOS vs truncation caps (AR models) ==")
for name, cap in [("RITA", 161), ("ProGen2", 200), ("ZymCTRL", 200)]:
    recs = load(name)
    lens = [len(s) for _, s in recs]
    at = sum(1 for L in lens if L == cap)
    under = [L for L in lens if L < cap]
    over = [L for L in lens if L > cap]
    print(f"  {name}: cap {cap} -> at cap {at}/1000, below (EOS fired) {len(under)}, "
          f"over {len(over)}; below-cap lens min {min(under)} med {sorted(under)[len(under)//2]}")

print("\n== B. ZymCTRL: which EC classes are forced-truncated? ==")
zym = load("ZymCTRL")
by_ec = defaultdict(list)
for h, s in zym:
    by_ec[kv(h)["EC"]].append(len(s))
trunc_classes = []
for ec in sorted(by_ec, key=lambda e: -sum(1 for L in by_ec[e] if L >= 200)):
    lens = by_ec[ec]
    n200 = sum(1 for L in lens if L >= 200)
    flag = " <-- essentially all truncated" if n200 >= len(lens) * 0.8 else ""
    if n200 >= len(lens) * 0.8:
        trunc_classes.append(ec)
    print(f"  EC {ec:10s} n={len(lens):3d} at200={n200:3d} med={sorted(lens)[len(lens)//2]:3d}{flag}")
print(f"  => {len(trunc_classes)}/{len(by_ec)} EC classes have >=80% of seqs cut at the 200 cap")

print("\n== C. ProtMamba: cap + within-context near-duplication ==")
pm = load("ProtMamba")
lens = Counter(len(s) for _, s in pm)
print(f"  lens: min {min(lens)} max {max(lens)}; n at max {lens[max(lens)]}; "
      f"n at min {lens[min(lens)]}")
by_ctx = defaultdict(list)
for h, s in pm:
    by_ctx[kv(h)["ctx"]].append(s)
def j4(a, b):
    ka = {a[i:i+4] for i in range(len(a)-3)}
    kb = {b[i:i+4] for i in range(len(b)-3)}
    return len(ka & kb) / len(ka | kb)
print("  ctx: n, mean pairwise 4-mer Jaccard (12 seqs sampled), median len")
worst = []
for ctx, seqs in sorted(by_ctx.items(), key=lambda x: -len(x[1]))[:20]:
    sample = seqs[:12]
    js = [j4(a, b) for a, b in combinations(sample, 2)]
    js.sort()
    m = js[len(js)//2] if js else 0.0
    worst.append((m, ctx))
    print(f"  {ctx:18s} n={len(seqs):3d} J_med={m:.3f} medlen={sorted(len(x) for x in seqs)[len(seqs)//2]}")
worst.sort(reverse=True)

print("\n== D. IF models: any exact wild-type regurgitation? (rec/seq_recovery max) ==")
for name, key in [("ESM-IF1", "rec"), ("Saprot", "rec"), ("ProteinMPNN", "seq_recovery")]:
    recs = load(name)
    vals = sorted(float(kv(h)[key.rstrip('_')]) for h, _ in recs)
    n100 = sum(1 for v in vals if v >= 1.0)
    print(f"  {name}: max {key}={vals[-1]:.3f}, >=1.0: {n100}")

print("\n== E. diffusion models: len == target_L exactly? (fixed-length by design) ==")
for name in ["DPLM", "EvoDiff", "ESM-3_Open"]:
    recs = load(name)
    fixed = all(len(s) == int(kv(h)["target_L"]) for h, s in recs)
    print(f"  {name}: every seq length == target_L -> {fixed}")

print("\n== F. RITA/ProGen2 below-cap length detail ==")
for name, cap in [("RITA", 161), ("ProGen2", 200)]:
    under = sorted(len(s) for _, s in load(name) if len(s) < cap)
    if under:
        print(f"  {name}: {len(under)} EOS seqs, lens {under[0]}..{under[-1]}, "
              f"distinct {len(set(under))}")
    else:
        print(f"  {name}: no seq below cap — EOS never fired")
