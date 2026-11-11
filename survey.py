#!/usr/bin/env python3
"""Survey generated protein sequences in sequences/*.fasta.

Checks per file and overall:
  - sequence counts, alphabet validity (non-standard residue chars)
  - length stats, header len=/target_L consistency
  - exact duplicates within file; duplicates shared across files
  - amino-acid composition vs UniRef50-like natural averages; full-alphabet
    coverage ("pangram" check) per file and per sequence
  - low-complexity signals: longest homopolymer run, per-seq Shannon entropy
  - M-start fraction, stop '*' presence
  - per-model header fields (rec, T, EC, pdb, ...)

Usage: python3 survey.py [--dir sequences] [--out survey-report.txt]
Stdlib only.
"""
import argparse
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

STANDARD_AA = set("ACDEFGHIKLMNPQRSTVWY")
# rough natural (UniRef50) frequencies for a composition sanity check
NATURAL_FRAC = {
    'A': .079, 'R': .051, 'N': .043, 'D': .053, 'C': .015,
    'Q': .034, 'E': .067, 'G': .069, 'H': .022, 'I': .059,
    'L': .101, 'K': .058, 'M': .024, 'F': .041, 'P': .048,
    'S': .069, 'T': .056, 'W': .013, 'Y': .031, 'V': .069,
}

def parse_fasta(path: Path):
    """Yield (header, seq) with sequence lines joined, whitespace-stripped."""
    header, chunks = None, []
    with open(path) as fh:
        for line in fh:
            line = line.rstrip("\n")
            if line.startswith(">"):
                if header is not None:
                    yield header, "".join(chunks)
                header, chunks = line[1:], []
            else:
                chunks.append(line.strip())
    if header is not None:
        yield header, "".join(chunks)

def longest_run(seq):
    best = cur = 1
    for i in range(1, len(seq)):
        cur = cur + 1 if seq[i] == seq[i - 1] else 1
        best = max(best, cur)
    return best

def shannon(seq):
    c = Counter(seq)
    n = len(seq)
    return -sum((v / n) * math.log2(v / n) for v in c.values())

def kv(header):
    """Parse key=value tokens out of a FASTA header."""
    out = {}
    for m in re.finditer(r"(\w+)=([\w.<>|,-]+)", header):
        out[m.group(1)] = m.group(2)
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="sequences")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    seqdir = Path(args.dir)
    files = sorted(seqdir.glob("*.fasta"))

    lines = []
    def p(s=""):
        lines.append(s)

    problems = []  # (severity, file, message)

    all_seqs_by_file = {}
    global_counter = defaultdict(list)   # seq -> list of (file, name)
    pangram_files = []

    for f in files:
        model = f.stem
        recs = list(parse_fasta(f))
        all_seqs_by_file[model] = recs
        n = len(recs)
        p(f"\n{'='*72}\n{model}  ({n} seqs, {f.name})")
        if n == 0:
            problems.append(("CRITICAL", model, "empty file"))
            continue

        chars = Counter()
        for _, s in recs:
            chars.update(s)
        bad = {c: k for c, k in chars.items() if c not in STANDARD_AA}

        lens = [len(s) for _, s in recs]
        lens_sorted = sorted(lens)
        med = lens_sorted[n // 2]
        p(f"  length: min {min(lens)}  med {med}  max {max(lens)}  mean {sum(lens)/n:.1f}")

        # header len= consistency
        mismatch = 0
        declared = []
        for h, s in recs:
            d = kv(h).get("len")
            if d is not None:
                declared.append(int(d))
                if int(d) != len(s):
                    mismatch += 1
        if declared:
            tgt = Counter(kv(h).get("target_L") for h, _ in recs if "target_L" in kv(h))
            p(f"  header len=: declared med {sorted(declared)[len(declared)//2]}, "
              f"{mismatch}/{n} mismatch actual")
            if tgt:
                if len(tgt) <= 20:
                    p(f"  target_L values: {dict(tgt)}")
                else:
                    t_ints = sorted(int(k) for k in tgt)
                    p(f"  target_L values: {len(tgt)} distinct, min {t_ints[0]} med {t_ints[len(t_ints)//2]} max {t_ints[-1]}")
        if mismatch:
            problems.append(("HIGH", model, f"{mismatch} headers declare len= != actual length"))

        if bad:
            p(f"  NON-STANDARD CHARS: {bad}")
            problems.append(("HIGH", model, f"non-standard residues {bad}"))
        lower = sum(v for c, v in chars.items() if c.islower())
        if lower:
            problems.append(("HIGH", model, f"{lower} lowercase residues (case-masking?)"))

        # duplicates within file
        seqs = [s for _, s in recs]
        dupcounts = Counter(seqs)
        dups = {s: c for s, c in dupcounts.items() if c > 1}
        ndupseq = sum(dups.values()) - len(dups)      # redundant copies
        p(f"  exact dup sequences within file: {len(dups)} distinct "
          f"({ndupseq} redundant copies, {len(dups)/n*100:.1f}% distinct-dup rate)")
        if dups:
            top = sorted(dups.items(), key=lambda x: -x[1])[:3]
            for s, c in top:
                p(f"    x{c}: {s[:50]}{'...' if len(s) > 50 else ''}")
            problems.append(("HIGH", model,
                f"{len(dups)} sequences appear >1x (worst x{max(dups.values())})"))

        # global registry for cross-file dupes
        for h, s in recs:
            global_counter[s].append((model, h.split()[0]))

        # composition
        total = sum(chars.values())
        comp = {a: chars.get(a, 0) / total for a in sorted(STANDARD_AA)}
        worst = sorted(((a, abs(comp[a] - NATURAL_FRAC[a])) for a in STANDARD_AA),
                       key=lambda x: -x[1])[:4]
        p("  composition: " + " ".join(f"{a}{comp[a]*100:.1f}%" for a in sorted(STANDARD_AA)))
        p("    biggest |Δ| vs natural: " +
          ", ".join(f"{a} {comp[a]-NATURAL_FRAC[a]:+.3f}" for a, _ in worst))

        # pangram: all 20 AAs
        covered = sum(1 for a in STANDARD_AA if chars.get(a, 0) > 0)
        pangram = covered == 20
        p(f"  alphabet coverage: {covered}/20 AAs" + ("  [PANGRAM]" if pangram else ""))
        if pangram:
            pangram_files.append(model)
        else:
            missing = [a for a in sorted(STANDARD_AA) if chars.get(a, 0) == 0]
            p(f"    missing: {''.join(missing)}")
            problems.append(("HIGH" if covered < 18 else "MED", model,
                             f"file never uses {covered < 20 and ''.join(missing) or ''}"))
        per_seq_full = sum(1 for s in seqs if set(s) >= STANDARD_AA)
        p(f"  sequences using all 20 AAs individually: {per_seq_full}/{n}")

        # M start, stops
        mstart = sum(1 for s in seqs if s.startswith("M"))
        p(f"  start with M: {mstart}/{n} ({mstart/n*100:.0f}%)")

        # low complexity
        maxrun = max(longest_run(s) for s in seqs)
        runs10 = sum(1 for s in seqs if longest_run(s) >= 10)
        ent = sorted(shannon(s) for s in seqs)
        p(f"  longest homopolymer run: {maxrun}; seqs with run>=10: {runs10}")
        p(f"  per-seq Shannon entropy (bits/aa): p5 {ent[int(.05*n)]:.2f} "
          f"med {ent[n//2]:.2f} min {ent[0]:.2f}")
        if runs10 > n * 0.05:
            problems.append(("MED", model, f"{runs10} seqs have homopolymer run >= 10"))
        if ent[0] < 2.0:
            problems.append(("MED", model,
                f"lowest-entropy seq {ent[0]:.2f} bits/aa (min {min(lens)} aa) — low complexity"))

        # header conditioning fields
        keys = Counter()
        for h, _ in recs:
            keys.update(kv(h).keys())
        interesting = [k for k in ("pdb", "EC", "T", "rec", "score", "seq_recovery",
                                   "model", "prompt", "ctx", "dir") if k in keys]
        for k in interesting:
            vals = Counter(kv(h).get(k) for h, _ in recs)
            if len(vals) <= 5:
                p(f"  header {k}: {dict(vals)}")
            else:
                try:
                    vs = sorted(float(v) for v in vals)
                except ValueError:
                    p(f"  header {k}: {len(vals)} distinct values")
                else:
                    p(f"  header {k}: {len(vals)} distinct, min {vs[0]:.3f} "
                      f"med {vs[len(vs)//2]:.3f} max {vs[-1]:.3f}")

    # cross-file duplicates
    p(f"\n{'='*72}\nCROSS-FILE DUPLICATES")
    cross = {s: locs for s, locs in global_counter.items()
             if len({m for m, _ in locs}) > 1}
    if cross:
        p(f"  {len(cross)} sequences appear in more than one model's file:")
        for s, locs in sorted(cross.items(), key=lambda x: -len(x[1]))[:10]:
            where = Counter(m for m, _ in locs)
            p(f"    {dict(where)}: {s[:50]}{'...' if len(s) > 50 else ''}")
        models_involved = sorted({m for s in cross for m, _ in cross[s]})
        problems.append(("CRITICAL", "+".join(models_involved),
                         f"{len(cross)} sequences duplicated ACROSS model files — contamination"))
    else:
        p("  none")

    p(f"\n{'='*72}\nPANGRAM SUMMARY: {len(pangram_files)}/{len(files)} files cover all 20 AAs")
    p("  " + ", ".join(f"{m}{'✓' if m in pangram_files else '✗'}" for m in all_seqs_by_file))

    p(f"\n{'='*72}\nPROBLEMS (severity order)")
    sev_order = {"CRITICAL": 0, "HIGH": 1, "MED": 2, "LOW": 3}
    for sev, f, msg in sorted(problems, key=lambda x: sev_order[x[0]]):
        p(f"  [{sev:8}] {f}: {msg}")
    if not problems:
        p("  none found")

    report = "\n".join(lines)
    print(report)
    if args.out:
        Path(args.out).write_text(report + "\n")
        print(f"\n[written to {args.out}]", file=__import__('sys').stderr)

if __name__ == "__main__":
    main()
