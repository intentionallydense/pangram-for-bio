#!/usr/bin/env python3
"""Follow-up checks from survey.py: conditioning sets, truncation ceilings,
length-adjusted alphabet coverage, degenerate-sequence examples."""
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

NAT = {'A':.079,'R':.051,'N':.043,'D':.053,'C':.015,'Q':.034,'E':.067,'G':.069,
       'H':.022,'I':.059,'L':.101,'K':.058,'M':.024,'F':.041,'P':.048,'S':.069,
       'T':.056,'W':.013,'Y':.031,'V':.069}
AA = sorted(NAT)

def parse(path):
    h, ch = None, []
    for line in open(path):
        line = line.rstrip("\n")
        if line.startswith(">"):
            if h: yield h, "".join(ch)
            h, ch = line[1:], []
        else:
            ch.append(line.strip())
    if h: yield h, "".join(ch)

def kv(h):
    return dict(re.findall(r"(\w+)=([\w.<>|,-]+)", h))

def load(name):
    return list(parse(Path("sequences") / f"{name}.fasta"))

print("== 1. ESM-3_Open degeneracy detail ==")
esm3 = load("ESM-3_Open")
frac_majority = sorted((Counter(s).most_common(1)[0][1] / len(s), i) for i, (h, s) in enumerate(esm3))
n50 = sum(1 for f, _ in frac_majority if f > 0.5)
n90 = sum(1 for f, _ in frac_majority if f > 0.9)
print(f"  seqs where one AA is >50% of the seq: {n50}/1000; >90%: {n90}/1000")
for f, i in frac_majority[-3:]:
    h, s = esm3[i]
    print(f"  worst {f:.2f} [{h}]: {s[:70]}...")
n_run = sum(1 for h, s in esm3 if max(len(x.group(0)) for x in re.finditer(r"(.)\1*", s)) >= 30)
print(f"  seqs with a homopolymer run >= 30: {n_run}")

print("\n== 2. conditioning sets ==")
for name, key in [("ESM-IF1", "pdb"), ("ProteinMPNN", "pdb"), ("Saprot", "chain")]:
    recs = load(name)
    vals = Counter(kv(h).get(key) for h, _ in recs)
    print(f"  {name} {key}: {len(vals)} distinct")
    if len(vals) <= 30:
        print(f"    {dict(vals.most_common())}")
    else:
        print(f"    top-5: {dict(vals.most_common(5))} ... max count={max(vals.values())}")
if_sets = {kv(h)["pdb"] for h, _ in load("ESM-IF1")}
mpnn_sets = {kv(h)["pdb"] for h, _ in load("ProteinMPNN")}
print(f"  ESM-IF1 ∩ ProteinMPNN pdb overlap: {len(if_sets & mpnn_sets)} shared "
      f"(IF1={len(if_sets)}, MPNN={len(mpnn_sets)})")
zym = Counter(kv(h)["EC"] for h, _ in load("ZymCTRL"))
print(f"  ZymCTRL EC classes ({len(zym)}): counts per class min {min(zym.values())} "
      f"max {max(zym.values())}")
ctx = Counter(kv(h).get("ctx") for h, _ in load("ProtMamba"))
print(f"  ProtMamba ctx: {len(ctx)} distinct, counts {sorted(ctx.values())}")

print("\n== 3. truncation ceilings ==")
for name in ["RITA", "ProGen2", "ZymCTRL", "ProtGPT2", "ProtMamba"]:
    recs = load(name)
    lens = Counter(len(s) for _, s in recs)
    L, c = lens.most_common(1)[0]
    at_cap = sum(v for k, v in lens.items() if k >= L)
    print(f"  {name}: modal len {L} ({c} seqs), at/above modal: {at_cap}/1000, "
          f"distinct lens {len(lens)}")

print("\n== 4. length-adjusted alphabet coverage ==")
print("  (observed mean distinct AAs per seq / expected under natural composition)")
for name in ["DPLM","ESM-3_Open","ESM-IF1","EvoDiff","ProGen2","ProtGPT2",
             "ProtMamba","ProteinMPNN","RITA","Saprot","ZymCTRL"]:
    recs = load(name)
    obs = exp = 0.0
    pang_o = pang_e = 0.0
    for _, s in recs:
        L = len(s)
        obs += len(set(s))
        exp += sum(1 - (1 - NAT[a]) ** L for a in AA)
        po = 1.0
        pe = 1.0
        for a in AA:
            pa = s.count(a) / L          # empirical composition
            po *= 1 - (1 - pa) ** L if pa > 0 else 1.0
        # expected pangram prob under natural comp at this length:
        pe_natural = math.prod(1 - (1 - NAT[a]) ** L for a in AA)
        pang_o += (1 if len(set(s)) == 20 else 0)
        pang_e += pe_natural
    print(f"  {name:12s} distinct-AA ratio {obs/exp:.3f}   "
          f"per-seq pangram: observed {pang_o/10:.0f}% vs expected-at-natural-comp {pang_e/10:.0f}%")

print("\n== 5. DPLM homopolymer runs by target_L ==")
dplm = load("DPLM")
by_t = defaultdict(list)
for h, s in dplm:
    t = int(kv(h)["target_L"])
    m = max(len(x.group(0)) for x in re.finditer(r"(.)\1*", s))
    by_t[t].append(m)
if len(by_t) <= 25:
    for t in sorted(by_t):
        runs = by_t[t]
        big = sum(1 for r in runs if r >= 10)
        print(f"  target_L={t}: n={len(runs)} maxrun={max(runs)} runs>=10: {big}")
else:
    by_bin = defaultdict(list)
    for t, runs in by_t.items():
        by_bin[(t // 50) * 50].extend(runs)
    for b in sorted(by_bin):
        runs = by_bin[b]
        big = sum(1 for r in runs if r >= 10)
        print(f"  target_L in [{b},{b+49}]: n={len(runs)} maxrun={max(runs)} runs>=10: {big}")

print("\n== 6. ProGen2 worst repeats ==")
pg = load("ProGen2")
worst = sorted(pg, key=lambda r: -max(len(x.group(0)) for x in re.finditer(r"(.)\1*", r[1])))[:2]
for h, s in worst:
    print(f"  [{h}] run={max(len(x.group(0)) for x in re.finditer(r'(.)\1*', s))}: {s[:70]}...")
