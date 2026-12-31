#!/usr/bin/env python3
"""Exact Option-1 MMseqs2 <25%-ID hygiene audit of wetlab_llm_v44 against all 107,331 v4.4 sequences.

Matches `round2/gen_lockbox_v44_unseen_gen.py` exactly:
  mmseqs easy-search -s 7.5 -e 5e-2 --min-seq-id 0.25 --alignment-mode 3 -c 0.0 --cov-mode 0
  hit condition: fident >= 0.25 and max(qcov, tcov) >= 0.30 and evalue <= 5e-2

Saves:
  - round2/eval_wetlab_llm_v44/lt25_hygiene_audit.json
  - round2/eval_wetlab_llm_v44/lt25_hygiene_report.txt
"""
from __future__ import annotations

import collections
import csv
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import numpy as np

ROUND2_DIR = Path(__file__).resolve().parent
PROJECT_DIR = ROUND2_DIR.parent
sys.path.insert(0, str(ROUND2_DIR))
import eval_lockbox_v44_regimes as ev  # noqa: E402
import eval_wetlab_llm_v44 as ew  # noqa: E402


def load_v4_role_map(v4_tsv: Path) -> Tuple[Dict[str, str], List[Tuple[str, str]]]:
    v4_role: Dict[str, str] = {}
    v4_recs: List[Tuple[str, str]] = []
    with v4_tsv.open("r", encoding="utf-8") as f:
        hdr = f.readline().rstrip("\n").split("\t")
        i_id = hdr.index("seq_id") if "seq_id" in hdr else 0
        i_seq = hdr.index("sequence") if "sequence" in hdr else hdr.index("seq")
        i_role = next((hdr.index(c) for c in ("role", "label", "is_synthetic", "source") if c in hdr), -1)
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) <= max(i_id, i_seq):
                continue
            qid, seq = p[i_id], p[i_seq].strip().upper()
            if not seq:
                continue
            v4_recs.append((qid, seq))
            if i_role >= 0:
                rval = p[i_role].strip().lower()
                v4_role[qid] = "nat" if (rval in ("nat", "natural", "bg_nat", "mf_train_only", "0") or "nat" in rval) else "syn"
            else:
                v4_role[qid] = "unk"
    return v4_role, v4_recs


def main() -> None:
    work_dir = ROUND2_DIR / "eval_wetlab_llm_v44"
    v4_tsv = ROUND2_DIR / "v4_split" / "v4_sequences.tsv"
    nat_npz = ROUND2_DIR / "lockbox_v44_unseen_gen" / "nat_inrange_sota_5fold.npz"

    with (work_dir / "wetlab_llm_manifest.tsv").open("r", encoding="utf-8", newline="") as f:
        man_rows = list(csv.DictReader(f, delimiter="\t"))
    with (work_dir / "wetlab_llm_scores.tsv").open("r", encoding="utf-8", newline="") as f:
        score_rows = list(csv.DictReader(f, delimiter="\t"))
    assert len(man_rows) == len(score_rows)

    print(f"[lt25] loading {v4_tsv}...")
    v4_role, v4_recs = load_v4_role_map(v4_tsv)
    print(f"[lt25] loaded {len(v4_recs):,} v4.4 sequences; running MMseqs2 easy-search (-s 7.5)...")

    hits: Dict[str, List[Tuple[str, float, float, float, float]]] = collections.defaultdict(list)
    with tempfile.TemporaryDirectory(prefix="wetlab_lt25_") as td:
        td_p = Path(td)
        v4_fa = td_p / "v4_all.fasta"
        q_fa = td_p / "query.fasta"
        out_tsv = td_p / "hits.tsv"
        tmp = td_p / "tmp"

        with v4_fa.open("w", encoding="utf-8") as f:
            for qid, seq in v4_recs:
                f.write(f">{qid}\n{seq}\n")
        with q_fa.open("w", encoding="utf-8") as f:
            for r in man_rows:
                f.write(f">{r['seq_id']}\n{r['sequence']}\n")

        subprocess.run(
            [
                "mmseqs", "easy-search", str(q_fa), str(v4_fa), str(out_tsv), str(tmp),
                "-s", "7.5", "-e", "5e-2", "--min-seq-id", "0.25",
                "--alignment-mode", "3", "-c", "0.0", "--cov-mode", "0", "--max-seqs", "200",
                "--format-output", "query,target,fident,qcov,tcov,evalue",
                "--threads", "8", "-v", "1",
            ],
            check=True,
        )
        if out_tsv.is_file():
            with out_tsv.open("r", encoding="utf-8") as f:
                for line in f:
                    parts = line.rstrip("\n").split("\t")
                    if len(parts) >= 6:
                        fid, qc, tc, evl = float(parts[2]), float(parts[3]), float(parts[4]), float(parts[5])
                        if fid >= 0.25 and max(qc, tc) >= 0.30 and evl <= 5e-2:
                            hits[parts[0]].append((parts[1], fid, qc, tc, evl))

    print(f"[lt25] queries={len(man_rows):,} -> {len(hits):,} have >=25%-ID hit in v4.4")

    # Classify each sequence's hit status
    hit_kind: List[str] = []
    max_fident: List[float] = []
    for r in man_rows:
        hs = hits.get(r["seq_id"], [])
        if not hs:
            hit_kind.append("clean_lt25")
            max_fident.append(0.0)
        else:
            roles = {v4_role.get(t, "unk") for t, *_ in hs}
            if roles == {"nat"}:
                hit_kind.append("hit_nat_only")
            elif roles == {"syn"}:
                hit_kind.append("hit_syn_only")
            else:
                hit_kind.append("hit_both")
            max_fident.append(max(fid for _, fid, *_ in hs))

    # Load natural lockbox scores for pAUC@2%
    nd = dict(np.load(nat_npz, allow_pickle=False))
    nat_strata = [str(x) for x in nd["strata"].tolist()]
    nat_lens = nd["seq_lens"].astype(int)
    nat_sota = (
        0.20 * nd["esm2_3b_fr_z"]
        + 0.25 * nd["esm2_3b_lora4_z"]
        + 0.15 * nd["progen3_3b_fr_z"]
        + 0.20 * nd["esmc_600m_fr_z"]
        + 0.20 * nd["esmc_600m_lora8_z"]
    ).mean(axis=0)
    nw_full = ev.build_balanced_neg_weights(nat_strata)
    short_idx = np.where((nat_lens >= 50) & (nat_lens <= 120))[0]
    nw_short = ev.build_balanced_neg_weights([nat_strata[i] for i in short_idx])

    sota_z = np.array([float(r["sota_5way_z"]) for r in score_rows], dtype=np.float64)
    thr_q99 = 2.116277
    thr_q999 = 2.8239

    def summarize_group(name: str, idxs: List[int]) -> Dict[str, Any]:
        clean = [i for i in idxs if hit_kind[i] == "clean_lt25"]
        hc = collections.Counter(hit_kind[i] for i in idxs)
        out: Dict[str, Any] = {
            "n_raw": len(idxs),
            "n_clean_lt25": len(clean),
            "drop_pct": round(100.0 * (1.0 - len(clean) / max(1, len(idxs))), 2),
            "hit_nat_only": hc["hit_nat_only"],
            "hit_syn_only": hc["hit_syn_only"],
            "hit_both": hc["hit_both"],
        }
        for tag, arr_idx in [("raw", idxs), ("clean_lt25", clean)]:
            if not arr_idx:
                out[tag] = None
                continue
            z = sota_z[arr_idx]
            pa3k, _, _ = ev.weighted_pauc_and_tpr(nat_sota, nw_full, z)
            pa50, _, _ = ev.weighted_pauc_and_tpr(nat_sota[short_idx], nw_short, z)
            out[tag] = {
                "tpr_q999": round(float((z >= thr_q999).mean()), 6),
                "tpr_q99": round(float((z >= thr_q99).mean()), 6),
                "pauc2_3k": round(float(pa3k), 6),
                "pauc2_50_120": round(float(pa50), 6),
            }
        return out

    groups = [
        ("ALL_LLM_ORCHESTRATED", [i for i, r in enumerate(man_rows) if r["is_llm_orchestrated"] == "1"]),
        ("anthropic_claude_binders (all)", [i for i, r in enumerate(man_rows) if r["cohort"] == "anthropic_claude_binders"]),
        ("  Anthropic confirmed_binders", [i for i, r in enumerate(man_rows) if r["cohort"] == "anthropic_claude_binders" and r["wetlab_binding"] == "True"]),
        ("  Anthropic <10 nM tight binders", [i for i, r in enumerate(man_rows) if r["cohort"] == "anthropic_claude_binders" and r["wetlab_binding"] == "True" and r["wetlab_kd_nM"] and float(r["wetlab_kd_nM"]) < 10.0]),
        ("  Anthropic Caliby (unseen IF)", [i for i, r in enumerate(man_rows) if r["cohort"] == "anthropic_claude_binders" and "Caliby" in r["seq_design_method"]]),
        ("pb_llm_anthropic", [i for i, r in enumerate(man_rows) if r["cohort"] == "pb_llm_anthropic"]),
        ("pb_llm_multi_agents (6 LLMs)", [i for i, r in enumerate(man_rows) if r["cohort"] == "pb_llm_multi_agents"]),
        ("pb_llm_community_method", [i for i, r in enumerate(man_rows) if r["cohort"] == "pb_llm_community_method"]),
        ("PB AlphaProteo (unseen)", [i for i, r in enumerate(man_rows) if r["backbone_method"] == "synthidbio-alphaproteo-parent"]),
        ("PB SynthIDBio MPNN no-WM", [i for i, r in enumerate(man_rows) if r["backbone_method"] == "synthidbio-proteinmpnn-no-watermark"]),
        ("PB SynthIDBio MPNN non-dist WM", [i for i, r in enumerate(man_rows) if r["backbone_method"] == "synthidbio-proteinmpnn-non-distortionary"]),
        ("PB BoltzGen de novo 50-120aa", [i for i, r in enumerate(man_rows) if r["backbone_method"] == "boltzgen" and 50 <= int(r["seq_len"]) <= 120]),
        ("PB BoltzGen VHH (>120aa)", [i for i, r in enumerate(man_rows) if r["backbone_method"] == "boltzgen" and int(r["seq_len"]) > 120 and (r["sequence"][:4] in ("QVQL","EVQL","DVQL","QVKL","EVKL") or "WFRQ" in r["sequence"] or "WYRQ" in r["sequence"])]),
        ("PB human_bdt (all)", [i for i, r in enumerate(man_rows) if r["cohort"] == "pb_human_bdt"]),
    ]

    results = {name: summarize_group(name, idxs) for name, idxs in groups}
    (work_dir / "lt25_hygiene_audit.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    lines = []
    lines.append("=" * 122)
    lines.append("STRICT <25%-ID HYGIENE AUDIT vs ALL 107,331 v4.4 SEQUENCES (MMseqs2 -s 7.5, fident>=0.25, max(qcov,tcov)>=0.30, e<=5e-2)")
    lines.append("=" * 122)
    hdr = f"{'Group':35s} | {'RAW':>4s}->{'CLN':>4s} ({'Drop':>5s}) [nat/syn/bth] | {'RAW TPR1':>8s}->{'CLN TPR1':>8s} ({'dTPR':>6s}) | {'RAW pA2':>7s}->{'CLN pA2':>7s}"
    lines.append(hdr)
    lines.append("-" * len(hdr))
    for name, m in results.items():
        r = m["raw"]
        c = m["clean_lt25"]
        rt = f"{100*r['tpr_q99']:6.1f}%" if r else "    N/A"
        ct = f"{100*c['tpr_q99']:6.1f}%" if c else "    N/A"
        dt = f"{100*(c['tpr_q99']-r['tpr_q99']):+5.1f}%" if (r and c) else "   N/A"
        rp = f"{r['pauc2_3k']:7.4f}" if r else "    N/A"
        cp = f"{c['pauc2_3k']:7.4f}" if c else "    N/A"
        brk = f"[{m['hit_nat_only']:3d}/{m['hit_syn_only']:3d}/{m['hit_both']:3d}]"
        lines.append(f"{name:35s} | {m['n_raw']:4d}->{m['n_clean_lt25']:4d} ({m['drop_pct']:4.1f}%) {brk} | {rt:>8s}->{ct:>8s} ({dt:>6s}) | {rp}->{cp}")

    txt = "\n".join(lines) + "\n"
    (work_dir / "lt25_hygiene_report.txt").write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
