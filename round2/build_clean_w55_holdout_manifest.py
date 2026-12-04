#!/usr/bin/env python3
"""Build a deterministic <25%-ID cleanliness manifest for the 2,682-seq Wave-5.5 stress hold-out
AND a bidirectional train-leak exclusion list for W5.5-mine + Wave-6 training pools.

Preserves byte-for-byte `global_idx` compatibility with v2.4/v2.5/v2.6 TSVs (does NOT mutate
`sequences_wave55_filtered/*.fasta` in place), while giving v2.7:
  1. `round2/w55_holdout_clean_manifest.tsv`: per-sequence `<25%-ID` cleanliness flags (`cov80` & `cov50`)
     against ALL synthetic training pools (Part-B 31 cells, W5.5-mine, Wave-6).
  2. `round2/w55_holdout_clean_lt25.fasta`: strictly `<25%-ID` (`cov80`) subset FASTA for standalone checks.
  3. `round2/w55_train_leak_exclusions.tsv`: exact `seq_sha256` list of W5.5-mine / Wave-6 sequences that
     share `>=25%-ID` (`-c 0.5 --cov-mode 2`) with ANY Wave-5.5 hold-out sequence, so v2.7 training drops
     them cleanly without shifting `global_idx`.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import train_lora_detector_v2_6 as v26  # noqa: E402
import train_pertoken_detector as base  # noqa: E402


def find_mmseqs_binary(explicit: str | None = None) -> Path:
    cands: List[Path] = []
    if explicit:
        cands.append(Path(explicit))
    which_p = shutil.which("mmseqs")
    if which_p:
        cands.append(Path(which_p))
    cands.append(HERE / ".natural_build" / "bin_x86_64" / "mmseqs" / "bin" / "mmseqs")
    for p in cands:
        if p.is_file():
            return p
    raise FileNotFoundError(
        "MMseqs2 binary not found. Pass --mmseqs or install mmseqs on PATH "
        "(expected round2/.natural_build/bin_x86_64/mmseqs/bin/mmseqs)."
    )


def seq_sha256(seq: str) -> str:
    return hashlib.sha256(seq.encode("ascii")).hexdigest()


def run_mmseqs_hits(
    mmseqs_bin: Path,
    query_seqs: Sequence[str],
    target_seqs: Sequence[str],
    target_tags: Sequence[str],
    work_dir: Path,
    tag: str,
    min_id: float = 0.25,
    evalue: str = "1e-2",
    cov: float = 0.8,
    cov_mode: int = 0,
    max_seqs: int = 1000,
    threads: int = 16,
    alignment_mode: Optional[int] = None,
) -> Tuple[np.ndarray, List[str], List[Tuple[int, int, float]]]:
    """Run MMseqs2 easy-search and return `(best_fident_per_query, best_pool_per_query, all_hit_pairs)`."""
    q_fa = work_dir / f"{tag}_q.fasta"
    t_fa = work_dir / f"{tag}_t.fasta"
    out_tsv = work_dir / f"{tag}_hits.tsv"
    tmp_dir = work_dir / f"{tag}_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    with q_fa.open("w", encoding="utf-8") as fq:
        for i, s in enumerate(query_seqs):
            fq.write(f">{i}\n{s}\n")
    with t_fa.open("w", encoding="utf-8") as ft:
        for j, s in enumerate(target_seqs):
            ft.write(f">{j}\n{s}\n")

    cmd = [
        str(mmseqs_bin),
        "easy-search",
        str(q_fa),
        str(t_fa),
        str(out_tsv),
        str(tmp_dir),
        "-s",
        "7.5",
        "-e",
        str(evalue),
        "--min-seq-id",
        f"{min_id:.4f}",
        "-c",
        f"{cov:.4f}",
        "--cov-mode",
        str(cov_mode),
        "--max-seqs",
        str(max_seqs),
        "--format-output",
        "query,target,fident",
        "--threads",
        str(threads),
        "-v",
        "0",
    ]
    if alignment_mode is not None:
        cmd.extend(["--alignment-mode", str(int(alignment_mode))])
    subprocess.run(cmd, check=True)

    best_id = np.zeros(len(query_seqs), dtype=np.float32)
    best_pool = [""] * len(query_seqs)
    pairs: List[Tuple[int, int, float]] = []
    if out_tsv.is_file():
        with out_tsv.open("r", encoding="utf-8") as fh:
            for line in fh:
                parts = line.rstrip("\n").split("\t")
                if len(parts) < 3:
                    continue
                qi, ti, fid = int(parts[0]), int(parts[1]), float(parts[2])
                if fid < min_id:
                    continue
                pairs.append((qi, ti, fid))
                if fid > best_id[qi]:
                    best_id[qi] = fid
                    best_pool[qi] = target_tags[ti]
    return best_id, best_pool, pairs


def main() -> None:
    ap = argparse.ArgumentParser(description="Build clean <25%-ID Wave-5.5 hold-out manifest & train-leak exclusions.")
    ap.add_argument("--natural-fasta", type=str, default=None)
    ap.add_argument("--wave5-dir", type=str, default=str(REPO_ROOT / "sequences_wave5_filtered"))
    ap.add_argument("--wave55-dir", type=str, default=str(REPO_ROOT / "sequences_wave55_filtered"))
    ap.add_argument("--wave6-dir", type=str, default=str(REPO_ROOT / "sequences_wave6_filtered"))
    ap.add_argument("--aux-natural-fasta", type=str, default=str(HERE / "natural_aux_hardmine_v26.fasta"))
    ap.add_argument("--holdout-frac", type=float, default=0.15)
    ap.add_argument("--mmseqs", type=str, default=None)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--manifest-out", type=str, default=str(HERE / "w55_holdout_clean_manifest.tsv"))
    ap.add_argument("--clean-fasta-out", type=str, default=str(HERE / "w55_holdout_clean_lt25.fasta"))
    ap.add_argument("--train-excl-out", type=str, default=str(HERE / "w55_train_leak_exclusions.tsv"))
    args = ap.parse_args()

    mmseqs_bin = find_mmseqs_binary(args.mmseqs)
    nat_p = Path(args.natural_fasta) if args.natural_fasta else base.resolve_default_natural_fasta()

    with contextlib.redirect_stdout(io.StringIO()):
        cells, nat = base.load_pertoken_benchmark_sequences(nat_p, wave5_dir=Path(args.wave5_dir))
        clean_names = list(cells.keys())
        base.filter_wave3_near_nat_90(cells)
        seen_locked = set(nat.seqs)
        for cd in cells.values():
            seen_locked.update(cd.seqs)

        w55_pools = base.load_wave55_auxiliary_pool(
            Path(args.wave55_dir), cells, holdout_frac=args.holdout_frac, extra_seen=seen_locked
        )
        w55_cell_names = [c for _, c, _ in base.WAVE55_AUX_SPECS if c in w55_pools]

        seen_plus_w55 = set(seen_locked)
        for wp in w55_pools.values():
            seen_plus_w55.update(wp.mine_seqs)
            seen_plus_w55.update(wp.eval_seqs)

        aux_p = v26.resolve_aux_natural_fasta(args.aux_natural_fasta)
        caps_st, fb_cap = v26.parse_aux_nat_caps(v26.DEFAULT_V26_AUX_NAT_CAPS_STR, 1500)
        aux_pools = v26.load_aux_natural_mining_pool_v26(aux_p, caps_st, fb_cap, extra_seen=seen_plus_w55)
        seen_plus_aux = set(seen_plus_w55)
        for ap_obj in aux_pools.values():
            seen_plus_aux.update(ap_obj.seqs)

        w6_dir = v26.resolve_wave6_dir(args.wave6_dir)
        w6_pools = v26.load_wave6_training_pool(w6_dir, cells=cells, cap_per_cell=0, extra_seen=seen_plus_aux)

    # Assemble W5.5 hold-out rows with exact canonical global_idx
    cur = len(nat.seqs) + sum(len(cells[c].seqs) for c in clean_names)
    holdout_rows: List[Dict[str, object]] = []
    for cname in w55_cell_names:
        wp = w55_pools[cname]
        cur += len(wp.mine_seqs)
        for loc_i, seq in enumerate(wp.eval_seqs):
            holdout_rows.append(
                {
                    "cell": cname,
                    "arch": wp.arch,
                    "conditioning": wp.conditioning,
                    "local_idx": loc_i,
                    "global_idx": cur + loc_i,
                    "seq": seq,
                    "sha256": seq_sha256(seq),
                }
            )
        cur += len(wp.eval_seqs)

    # Assemble ALL synthetic training targets (Part-B all folds, W5.5-mine, Wave-6)
    target_seqs: List[str] = []
    target_tags: List[str] = []
    target_meta: List[Tuple[str, str, str]] = []  # (pool_tag, cell_name, seq_sha256)
    for cname in clean_names:
        for s in cells[cname].seqs:
            target_seqs.append(s)
            target_tags.append("partb")
            target_meta.append(("partb", cname, seq_sha256(s)))
    for cname in w55_cell_names:
        for s in w55_pools[cname].mine_seqs:
            target_seqs.append(s)
            target_tags.append("w55_mine")
            target_meta.append(("w55_mine", cname, seq_sha256(s)))
    for cname, w6p in w6_pools.items():
        for s in w6p.mine_seqs:
            target_seqs.append(s)
            target_tags.append("wave6")
            target_meta.append(("wave6", cname, seq_sha256(s)))

    q_seqs = [str(r["seq"]) for r in holdout_rows]
    print(
        f"[CleanW55] Searching {len(q_seqs):,} W5.5 hold-out seqs vs {len(target_seqs):,} synthetic targets "
        f"(Part-B + W5.5-mine + Wave-6) using {mmseqs_bin}...",
        flush=True,
    )

    with tempfile.TemporaryDirectory(prefix="clean_w55_manifest_") as td_s:
        td = Path(td_s)
        id80, pool80, _ = run_mmseqs_hits(
            mmseqs_bin, q_seqs, target_seqs, target_tags, td, "cov80",
            min_id=0.25, evalue="1e-2", cov=0.80, cov_mode=0, max_seqs=1000, threads=args.threads,
        )
        id50, pool50, pairs50 = run_mmseqs_hits(
            mmseqs_bin, q_seqs, target_seqs, target_tags, td, "cov50",
            min_id=0.25, evalue="1e-2", cov=0.50, cov_mode=2, max_seqs=1000, threads=args.threads,
        )

    # Identify W5.5-mine & Wave-6 training seqs hitting ANY W5.5 hold-out seq at >=25%-ID (cov50)
    excl_best: Dict[str, Tuple[str, str, float, str]] = {}
    for qi, ti, fid in pairs50:
        ptag, tcname, tsha = target_meta[ti]
        if ptag not in ("w55_mine", "wave6"):
            continue
        prev = excl_best.get(tsha)
        if prev is None or fid > prev[2]:
            excl_best[tsha] = (ptag, tcname, fid, str(holdout_rows[qi]["cell"]))

    man_p = Path(args.manifest_out)
    man_p.parent.mkdir(parents=True, exist_ok=True)
    man_lines = [
        "cell\tarch\tconditioning\tlocal_idx\tglobal_idx\traw_len\tseq_sha256\t"
        "max_id_cov80\tclosest_pool_cov80\tis_clean_lt25_cov80\t"
        "max_id_cov50\tclosest_pool_cov50\tis_clean_lt25_cov50"
    ]
    fa_lines: List[str] = []
    cell_leak80 = Counter()
    cell_leak50 = Counter()
    cell_tot = Counter()

    for i, r in enumerate(holdout_rows):
        c80 = int(id80[i] < 0.25)
        c50 = int(id50[i] < 0.25)
        cname = str(r["cell"])
        cell_tot[cname] += 1
        if not c80:
            cell_leak80[cname] += 1
        if not c50:
            cell_leak50[cname] += 1
        seq = str(r["seq"])
        man_lines.append(
            f"{cname}\t{r['arch']}\t{r['conditioning']}\t{r['local_idx']}\t{r['global_idx']}\t{len(seq)}\t{r['sha256']}\t"
            f"{float(id80[i]):.4f}\t{pool80[i] or 'none'}\t{c80}\t"
            f"{float(id50[i]):.4f}\t{pool50[i] or 'none'}\t{c50}"
        )
        if c80:
            fa_lines.append(
                f">w55_clean|{cname}|gi={r['global_idx']}|loc={r['local_idx']}|sha={str(r['sha256'])[:12]}\n{seq}"
            )

    man_p.write_text("\n".join(man_lines) + "\n", encoding="utf-8")
    Path(args.clean_fasta_out).write_text("\n".join(fa_lines) + "\n", encoding="utf-8")

    excl_p = Path(args.train_excl_out)
    excl_lines = ["pool\tcell\tseq_sha256\tmax_id_to_w55_holdout\thit_holdout_cell"]
    for tsha, (ptag, tcname, fid, hcell) in sorted(excl_best.items(), key=lambda kv: (kv[1][0], kv[1][1], -kv[1][2])):
        excl_lines.append(f"{ptag}\t{tcname}\t{tsha}\t{fid:.4f}\t{hcell}")
    excl_p.write_text("\n".join(excl_lines) + "\n", encoding="utf-8")

    n_tot = len(holdout_rows)
    n_clean80 = int(np.sum(id80 < 0.25))
    n_clean50 = int(np.sum(id50 < 0.25))
    n_excl_w55 = sum(1 for v in excl_best.values() if v[0] == "w55_mine")
    n_excl_w6 = sum(1 for v in excl_best.values() if v[0] == "wave6")
    print(f"[CleanW55] Wrote manifest -> {man_p}", flush=True)
    print(f"[CleanW55] Wrote clean FASTA ({n_clean80:,}/{n_tot:,} seqs) -> {args.clean_fasta_out}", flush=True)
    print(
        f"[CleanW55] Wrote train exclusions ({len(excl_best):,} seqs: w55_mine={n_excl_w55}, wave6={n_excl_w6}) -> {excl_p}",
        flush=True,
    )
    print(
        f"[CleanW55] Summary: clean_cov80={n_clean80}/{n_tot} (leaked={n_tot - n_clean80}, {100*(n_tot-n_clean80)/n_tot:.1f}%), "
        f"clean_cov50={n_clean50}/{n_tot} (leaked={n_tot - n_clean50}, {100*(n_tot-n_clean50)/n_tot:.1f}%)",
        flush=True,
    )
    for cname in w55_cell_names:
        print(
            f"  {cname:<24}: N={cell_tot[cname]:4d} | leak_cov80={cell_leak80[cname]:3d} | leak_cov50={cell_leak50[cname]:3d}",
            flush=True,
        )


if __name__ == "__main__":
    main()
