#!/usr/bin/env python3
"""Diagnose why ESM-3 targets fail: replay generation with detailed per-target filter stats."""
import json, sys, os, random, time
from pathlib import Path
from collections import Counter

sys.path.insert(0, str(Path(__file__).parent))
from common import CANONICAL_AA, is_valid_synthetic_seq, parse_fasta, shannon_entropy, longest_homopolymer_run

def main():
    manifest = json.loads(Path(os.path.expanduser("~/plm_gen/inputs_round2/manifest.json")).read_text())
    pool = list(manifest["afdb_pools"]["ESM-3_Open"])

    # Load the successful accessions from the output
    out_fasta = Path(os.path.expanduser("~/plm_gen/sequences_round2/ESM-3_Open.fasta"))
    successful_accs = set()
    if out_fasta.exists():
        for hdr, _ in parse_fasta(out_fasta):
            for tok in hdr.split():
                if tok.startswith("pdb=AF-"):
                    successful_accs.add(tok.replace("pdb=AF-", ""))

    failed_entries = [e for e in pool if e["acc"] not in successful_accs]
    print(f"Successful: {len(successful_accs)}, Failed: {len(failed_entries)}")

    # Length distribution of failures
    fail_lengths = [int(e["length"]) for e in failed_entries]
    ok_lengths = [int(e["length"]) for e in pool if e["acc"] in successful_accs]

    print(f"\n=== Length distribution ===")
    for label, lengths in [("Failed", fail_lengths), ("Successful", ok_lengths)]:
        if not lengths:
            continue
        bins = {"<80": 0, "80-150": 0, "150-300": 0, "300-500": 0}
        for l in lengths:
            if l < 80: bins["<80"] += 1
            elif l < 150: bins["80-150"] += 1
            elif l < 300: bins["150-300"] += 1
            else: bins["300-500"] += 1
        total = len(lengths)
        print(f"  {label} (n={total}, mean={sum(lengths)/total:.0f}, median={sorted(lengths)[total//2]}):")
        for k, v in bins.items():
            print(f"    {k}: {v} ({100*v/total:.1f}%)")

    # Now do a diagnostic generation pass on the failed targets
    print(f"\n=== Diagnostic generation on {len(failed_entries)} failed targets ===")

    import torch
    from esm.models.esm3 import ESM3
    from esm.sdk.api import ESMProtein, GenerationConfig

    model = ESM3.from_pretrained("esm3_sm_open_v1").to("cuda").eval()

    reasons = Counter()
    per_target_details = []

    for entry in failed_entries:
        acc = entry["acc"]
        L = int(entry["length"])
        try:
            prot = ESMProtein.from_pdb(entry["pdb_path"])
            wt = prot.sequence or entry["native_seq"]
            if len(wt) != L or prot.coordinates is None:
                reasons["load_fail"] += 1
                continue
        except Exception:
            reasons["load_fail"] += 1
            continue

        # Try multiple temps, multiple attempts
        target_reasons = []
        for temp in [0.5, 0.7, 0.8, 0.9, 1.0, 1.1, 1.3]:
            steps = min(L, 64)
            prompt = ESMProtein(coordinates=prot.coordinates, sequence="_" * L)
            config = GenerationConfig(track="sequence", num_steps=steps, temperature=temp, schedule="cosine")

            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out_p = model.generate(prompt, config)

            s = (getattr(out_p, "sequence", "") or "").upper()

            if len(s) != L:
                target_reasons.append(f"T={temp}: wrong_length ({len(s)} vs {L})")
                continue
            if any(c not in CANONICAL_AA for c in s):
                non_canon = [c for c in s if c not in CANONICAL_AA]
                target_reasons.append(f"T={temp}: non_canonical ({Counter(non_canon).most_common(3)})")
                continue

            rec = sum(a == b for a, b in zip(s, wt)) / L
            ent = shannon_entropy(s)
            hp = longest_homopolymer_run(s)
            top_frac = Counter(s).most_common(1)[0][1] / L

            if rec >= 0.90:
                target_reasons.append(f"T={temp}: high_recovery ({rec:.3f})")
                reasons["high_recovery"] += 1
            elif ent < 2.85:
                target_reasons.append(f"T={temp}: low_entropy ({ent:.2f})")
                reasons["low_entropy"] += 1
            elif hp > 9:
                target_reasons.append(f"T={temp}: homopolymer ({hp})")
                reasons["homopolymer"] += 1
            elif top_frac > 0.35:
                target_reasons.append(f"T={temp}: single_aa_dom ({top_frac:.2f})")
                reasons["single_aa_dom"] += 1
            else:
                target_reasons.append(f"T={temp}: WOULD_PASS (rec={rec:.3f}, ent={ent:.2f}, hp={hp})")
                reasons["would_pass_now"] += 1

        per_target_details.append((acc, L, target_reasons))
        if len(per_target_details) % 20 == 0:
            print(f"  Diagnosed {len(per_target_details)}/{len(failed_entries)}...")

    print(f"\n=== Aggregate failure reasons (across all temps) ===")
    for reason, count in reasons.most_common():
        print(f"  {reason}: {count}")

    print(f"\n=== Sample per-target details (first 30) ===")
    for acc, L, details in per_target_details[:30]:
        print(f"\n  {acc} (L={L}):")
        for d in details:
            print(f"    {d}")

if __name__ == "__main__":
    main()
