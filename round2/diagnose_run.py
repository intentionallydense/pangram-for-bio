#!/usr/bin/env python3
"""Post-run diagnosis for a per-token detector training run (written for `v2.6`, re-runnable for later versions).

Reads only what a run leaves in the repo (`oof_predictions_<ver>.tsv`, `wave55_stress_predictions_<ver>.tsv`, the
aux-natural FASTA pools, the Wave-5 / 5.5 / 6 FASTA dirs) and answers, with paired tests + MMseqs2 identity searches:

   1. headline reproduction from the TSVs
   2. fixed-threshold bootstrap CIs (how large is one "point" on a single fold?)
   3. paired per-cell change, current winner vs previous winner (Part-B and the Wave-5.5 hold-out), and which cells carry it
   4. do eval synthetics have natural relatives inside the training aux-natural pools?  (identity-binned TPR)
   5. is the Wave-5.5 "unseen" hold-out really <25%-ID to the synthetic training pools?
   6. do Part-B eval sequences have relatives in Wave-6?
   7. fold-0 synthetic budgets actually used (anchors + Wave-5.5 + Wave-6 caps) vs what was available
   8. LoRA vs the frozen head trained on the same data
   9. length profile of FPR / TPR and of the natural pools
  10. logit ensembles of the saved modes

No GPU, no network, no repo writes except `--report`.  MMseqs2 scratch goes to `--work-dir` (a /tmp dir).

  .venv/bin/python round2/diagnose_run.py                       # v2.6 defaults
  .venv/bin/python round2/diagnose_run.py --ver v2_7 --cur <winner mode> --prev lora_r32_qkv_ffn_bestep \\
      --frozen v27_head16_frozen --init v27_head5_init --aux-pool v27=round2/<new pool>.fasta \\
      --aux-pool v26=round2/natural_aux_hardmine_v26.fasta --budgets-module train_lora_detector_v2_7
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import io
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

CONDS = ("homolog", "uncond", "structure", "ec_tag")
LEN_EDGES = (0, 100, 150, 200, 250, 300, 400, 520)
ID_EDGES = (0.0, 0.2, 0.5, 0.7, 0.9, 1.01)
TWIN_EDGES = (0.0, 0.25, 0.5, 0.7, 0.9, 1.01)
FOLD = 0
N_FOLDS = 5


# ----------------------------------------------------------------------------- io helpers
def read_tsv(p: Path) -> dict:
    with open(p) as f:
        rd = csv.reader(f, delimiter="\t")
        hdr = next(rd)
        rows = list(rd)
    out = {}
    for j, h in enumerate(hdr):
        col = [r[j] for r in rows]
        try:
            out[h] = np.array(col, dtype=np.float64)
        except ValueError:
            out[h] = np.array(col, dtype=object)
    return out


def read_fasta(p: Path) -> list[tuple[str, str]]:
    name, recs = None, []
    with open(p) as f:
        for line in f:
            if line.startswith(">"):
                name = line[1:].strip()
                recs.append([name, ""])
            elif name is not None:
                recs[-1][1] += line.strip()
    return [(h, s) for h, s in recs]


class Report:
    """print() to stdout and collect for the report file."""

    def __init__(self, path: Path | None):
        self.path = path
        self.buf: list[str] = []

    def __call__(self, s: str = "") -> None:
        print(s, flush=True)
        self.buf.append(s)

    def banner(self, title: str) -> None:
        self()
        self("=" * 118)
        self(title)
        self("=" * 118)

    def save(self) -> None:
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text("\n".join(self.buf) + "\n", encoding="utf-8")
            print(f"[write] {self.path}", flush=True)


def mcnemar(pa: np.ndarray, pb: np.ndarray) -> tuple[int, int, float]:
    """`pa` / `pb`: boolean 'caught' vectors of model A / model B on the same sequences (exact binomial McNemar)."""
    a_only = int((pa & ~pb).sum())
    b_only = int((~pa & pb).sum())
    p = binomtest(min(a_only, b_only), a_only + b_only, 0.5).pvalue if a_only + b_only else 1.0
    return a_only, b_only, p


def mmseqs_best(mmseqs: Path, queries: list[str], targets: list[str], tags: list[str], work: Path, name: str, *,
                min_id: str, evalue: str, cov: str, cov_mode: str, max_seqs: int, threads: int, sens: str = "7.5"):
    """`mmseqs easy-search` queries vs targets.  `tags[i]` names the pool of target `i`.
    Returns ({tag: best fident per query}, {tag: index of that best target per query})."""
    work.mkdir(parents=True, exist_ok=True)
    qfa, tfa, out = work / f"{name}.q.fa", work / f"{name}.t.fa", work / f"{name}.hits.tsv"
    with open(qfa, "w") as f:
        for i, s in enumerate(queries):
            f.write(f">q{i}\n{s}\n")
    with open(tfa, "w") as f:
        for i, s in enumerate(targets):
            f.write(f">t{i}\n{s}\n")
    cmd = [str(mmseqs), "easy-search", str(qfa), str(tfa), str(out), str(work / f"{name}.mms"),
           "-s", sens, "-e", evalue, "--min-seq-id", min_id, "-c", cov, "--cov-mode", cov_mode,
           "--max-seqs", str(max_seqs), "--threads", str(threads), "-v", "0",
           "--format-output", "query,target,pident,fident,qcov,tcov,evalue,alnlen"]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    uniq = list(dict.fromkeys(tags))
    best = {tg: np.zeros(len(queries)) for tg in uniq}
    best_t = {tg: np.full(len(queries), -1, dtype=np.int64) for tg in uniq}
    with open(out) as f:
        for line in f:
            q, t, _pid, fid, _qc, _tc, _ev, _al = line.rstrip("\n").split("\t")
            qi, ti, fid = int(q[1:]), int(t[1:]), float(fid)
            tg = tags[ti]
            if fid > best[tg][qi]:
                best[tg][qi] = fid
                best_t[tg][qi] = ti
    return best, best_t


# ----------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ver", default="v2_6")
    ap.add_argument("--oof", default=None, help="default round2/oof_predictions_<ver>.tsv")
    ap.add_argument("--w55", default=None, help="default round2/wave55_stress_predictions_<ver>.tsv")
    ap.add_argument("--cur", default="lora_r32_qkv_ffn_bestep", help="current run's winner (mode name in the TSVs)")
    ap.add_argument("--prev", default="v25_r32_ffn_wise", help="previous run's winner as imported into the current TSVs ('' to skip)")
    ap.add_argument("--frozen", default="v26_head16_frozen", help="frozen-backbone head trained on the current data ('' to skip)")
    ap.add_argument("--init", default="v26_head5_init", help="frozen-backbone init head of the LoRA arms ('' to skip)")
    ap.add_argument("--aux-pool", action="append", default=None, metavar="NAME=PATH",
                    help="training aux-natural pool FASTA, repeatable; the FIRST one is the pool the current run trained on, the second the previous run's")
    ap.add_argument("--w5-dir", default=str(REPO / "sequences_wave5_filtered"))
    ap.add_argument("--w55-dir", default=str(REPO / "sequences_wave55_filtered"))
    ap.add_argument("--w6-dir", default=str(REPO / "sequences_wave6_filtered"))
    ap.add_argument("--budgets-module", default="train_lora_detector_v2_6",
                    help="trainer module imported to reproduce fold-0 synthetic budgets ('' to skip section 7)")
    ap.add_argument("--mmseqs", default=str(HERE / ".natural_build/bin_x86_64/mmseqs/bin/mmseqs"))
    ap.add_argument("--work-dir", default=f"/tmp/pangram_diag_{os.getpid()}")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--report", default=None, help="default round2/diagnose_<ver>_report.txt ('' = stdout only)")
    args = ap.parse_args()

    oof_p = Path(args.oof) if args.oof else HERE / f"oof_predictions_{args.ver}.tsv"
    w55_p = Path(args.w55) if args.w55 else HERE / f"wave55_stress_predictions_{args.ver}.tsv"
    rep = Report(None if args.report == "" else (Path(args.report) if args.report else HERE / f"diagnose_{args.ver}_report.txt"))
    work = Path(args.work_dir)
    mmseqs = Path(args.mmseqs)
    if not mmseqs.is_file():
        alt = HERE / "inputs_cache/bin/mmseqs/bin/mmseqs"
        if not alt.is_file():
            sys.exit(f"MMseqs2 not found at {mmseqs}")
        mmseqs = alt

    oof = read_tsv(oof_p)
    w55t = read_tsv(w55_p)
    is_nat = oof["kind"] == "natural"
    src, cond_o = oof["source"][~is_nat], oof["conditioning"][~is_nat]
    wcell, wcond = w55t["cell"], w55t["conditioning"]
    cells_pb, cells_w = sorted(set(src)), sorted(set(wcell))
    idx_pb = {c: np.flatnonzero(src == c) for c in cells_pb}
    idx_w = {c: np.flatnonzero(wcell == c) for c in cells_w}
    avail = sorted(h[len("logit_"):] for h in oof if h.startswith("logit_") and ("ens_" + h) in w55t)

    NAMES = {"cur": args.cur, "prev": args.prev, "frozen": args.frozen, "init": args.init}
    for k, m in NAMES.items():
        if m and m not in avail:
            sys.exit(f"mode {m!r} not present in {oof_p.name}; available: {avail}")
    M = {k: (oof["logit_" + m], w55t["ens_logit_" + m]) for k, m in NAMES.items() if m}
    label = {k: f"{k}={m}" for k, m in NAMES.items() if m}
    ens = {}
    if {"cur", "prev", "frozen"} <= M.keys():
        ens["mean(cur, prev, frozen)"] = tuple((M["cur"][i] + M["prev"][i] + M["frozen"][i]) / 3.0 for i in (0, 1))
    if {"cur", "frozen"} <= M.keys():
        ens["mean(cur, frozen)"] = tuple((M["cur"][i] + M["frozen"][i]) / 2.0 for i in (0, 1))

    def metrics(lg, wl):
        """cell-balanced Part-B + W5.5 metrics at the 99th pct of eval naturals."""
        nat, syn = lg[is_nat], lg[~is_nat]
        t = float(np.quantile(nat, 0.99))
        per_pb = {c: float(np.mean(syn[idx_pb[c]] > t)) for c in cells_pb}
        per_w = {c: float(np.mean(wl[idx_w[c]] > t)) for c in cells_w}
        auc_pb = float(np.mean([roc_auc_score(np.r_[np.ones(len(idx_pb[c])), np.zeros(len(nat))], np.r_[syn[idx_pb[c]], nat]) for c in cells_pb]))
        auc_w = float(np.mean([roc_auc_score(np.r_[np.ones(len(idx_w[c])), np.zeros(len(nat))], np.r_[wl[idx_w[c]], nat]) for c in cells_w]))
        return t, per_pb, per_w, auc_pb, auc_w

    ALL = dict.fromkeys(["trim"] + [m for m in NAMES.values() if m] + [m for m in avail if m.startswith("lora_")])
    calc = {m: metrics(oof["logit_" + m], w55t["ens_logit_" + m]) for m in ALL}
    thr = {k: calc[m][0] for k, m in NAMES.items() if m}

    rep.banner(f"POST-RUN DIAGNOSIS of {oof_p.name} + {w55_p.name}")
    rep(f"  eval fold(s) {sorted(set(oof['fold'][is_nat].astype(int).tolist()))} | {int(is_nat.sum())} eval naturals | "
        f"{int((~is_nat).sum())} Part-B eval synthetics in {len(cells_pb)} cells | {len(wcell)} Wave-5.5 hold-out evaders in {len(cells_w)} cells | "
        f"{sum(int((src == c).sum()) <= 40 for c in cells_pb)} Part-B cells have <= 40 eval sequences (one sequence = {100/40:.1f} points in that cell)")

    # ------------------------------------------------------------------ 1
    rep.banner("1. HEADLINES REPRODUCED FROM THE TSVs (cell-balanced = unweighted mean of per-cell rates; threshold = 99th pct of eval naturals)")
    rep(f"{'mode':40s} {'PB CB AUROC':>11s} {'PB CB@1%Pool':>12s} {'W55 CB AUROC':>12s} {'W55 CB TPR@1%P':>14s} {'W55 pooled@1%P':>14s} {'thr':>7s}")
    for m, (t, pp, pw, ap, aw) in calc.items():
        rep(f"{m:40s} {ap:11.3f} {100*np.mean(list(pp.values())):11.2f}% {aw:12.3f} {100*np.mean(list(pw.values())):13.2f}% {100*np.mean(w55t['ens_logit_' + m] > t):13.2f}% {t:+7.3f}")

    # ------------------------------------------------------------------ 2
    rng = np.random.RandomState(0)
    NB = int(args.boot)
    pb_boot = {c: [rng.choice(len(idx_pb[c]), len(idx_pb[c]), replace=True) for _ in range(NB)] for c in cells_pb}
    w_boot = {c: [rng.choice(len(idx_w[c]), len(idx_w[c]), replace=True) for _ in range(NB)] for c in cells_w}

    def boot(lg, wl, t):
        syn = lg[~is_nat]
        bp = np.array([np.mean([np.mean(syn[idx_pb[c]][pb_boot[c][b]] > t) for c in cells_pb]) for b in range(NB)])
        bw = np.array([np.mean([np.mean(wl[idx_w[c]][w_boot[c][b]] > t) for c in cells_w]) for b in range(NB)])
        return bp, bw

    def ci(x):
        return f"{100*np.mean(x):+6.2f} [{100*np.percentile(x, 2.5):+6.2f}, {100*np.percentile(x, 97.5):+6.2f}] P(>0)={np.mean(x > 0):.3f}"

    both = {**M, **ens}
    boots = {k: boot(v[0], v[1], float(np.quantile(v[0][is_nat], 0.99))) for k, v in both.items()}
    rep.banner(f"2. FIXED-THRESHOLD BOOTSTRAP ({NB} reps; resample eval sequences within each cell, threshold held at the fold's 99th pct). "
               "Which 2,400 naturals define the threshold adds further noise (sd of the 99th pct ~ 0.25 logit).")
    for k, (bp, bw) in boots.items():
        rep(f"{label.get(k, k):44s} PB {100*np.mean(bp):6.2f}% [{100*np.percentile(bp, 2.5):5.2f}, {100*np.percentile(bp, 97.5):5.2f}]   "
            f"W55 {100*np.mean(bw):6.2f}% [{100*np.percentile(bw, 2.5):5.2f}, {100*np.percentile(bw, 97.5):5.2f}]")
    pairs = []
    if {"cur", "prev"} <= M.keys():
        pairs.append(("cur - prev", "cur", "prev"))
    if {"frozen", "cur"} <= M.keys():
        pairs.append(("frozen - cur", "frozen", "cur"))
    if {"frozen", "init"} <= M.keys():
        pairs.append(("frozen - init (2 frozen heads, same data)", "frozen", "init"))
    pairs += [(f"{e} - cur", e, "cur") for e in ens]
    rep("  paired differences (same resamples for both models):")
    for nm, x, y in pairs:
        rep(f"    {nm:44s} PB {ci(boots[x][0] - boots[y][0])} | W55 {ci(boots[x][1] - boots[y][1])}")

    # ------------------------------------------------------------------ 3
    def paired_table(title, per_a, per_b, la, lb, cell_list, conds, cond_of):
        rep.banner(title)
        rep(f"{'cell':24s} {'cond':10s} {'N':>5s} {'prev':>8s} {'cur':>8s} {'delta':>7s} | {'prev-only':>8s} {'cur-only':>8s} {'p':>8s} | share of CB delta")
        grp: dict[str, list] = {}
        for c in cell_list:
            mk = cond_of == c
            pa, pb_ = la[mk] > thr["prev"], lb[mk] > thr["cur"]
            ao, bo, p = mcnemar(pa, pb_)
            d = 100 * (pb_.mean() - pa.mean())
            rep(f"{c:24s} {conds[mk][0]:10s} {int(mk.sum()):5d} {100*pa.mean():7.1f}% {100*pb_.mean():7.1f}% {d:+6.1f} | {ao:8d} {bo:8d} {p:8.3g} | {d/len(cell_list):+6.2f}")
            grp.setdefault(conds[mk][0], []).append((pa, pb_))
        a_all, b_all = np.mean(list(per_a.values())), np.mean(list(per_b.values()))
        rep(f"  CELL-BALANCED ({len(cell_list)} cells){'':17s} {100*a_all:7.2f}% {100*b_all:7.2f}% {100*(b_all-a_all):+6.2f}")
        for cg in CONDS:
            if cg not in grp:
                continue
            pa, pb_ = (np.concatenate([x[0] for x in grp[cg]]), np.concatenate([x[1] for x in grp[cg]]))
            ao, bo, p = mcnemar(pa, pb_)
            ca, cb_ = (np.mean([x[0].mean() for x in grp[cg]]), np.mean([x[1].mean() for x in grp[cg]]))
            rep(f"    {cg:10s} cells={len(grp[cg]):2d} N={len(pa):5d}  cell-balanced {100*ca:5.1f}% -> {100*cb_:5.1f}% ({100*(cb_-ca):+5.1f}) | prev-only={ao:4d} cur-only={bo:4d}  p={p:.3g}")
        top = sorted(cell_list, key=lambda c: -abs(per_b[c] - per_a[c]))[:2]
        rest_a = np.mean([per_a[c] for c in cell_list if c not in top])
        rest_b = np.mean([per_b[c] for c in cell_list if c not in top])
        rep("  two cells carrying most of the delta: " + " and ".join(
            f"{c} ({100*(per_b[c]-per_a[c]):+.1f} on N={int((cond_of == c).sum())})" for c in top)
            + f"; cell-balanced WITHOUT them: {100*rest_a:.2f}% -> {100*rest_b:.2f}% ({100*(rest_b-rest_a):+.2f})")

    if "cur" in M and "prev" in M:
        paired_table("3a. PART-B EVAL, PAIRED: previous winner vs current winner (each at its own 1% threshold)",
                     calc[args.prev][1], calc[args.cur][1], M["prev"][0][~is_nat], M["cur"][0][~is_nat], cells_pb, cond_o, src)
        paired_table("3b. WAVE-5.5 HOLD-OUT, PAIRED: previous winner vs current winner",
                     calc[args.prev][2], calc[args.cur][2], M["prev"][1], M["cur"][1], cells_w, wcond, wcell)

    # ------------------------------------------------------------------ sequences for sections 4-7 and 9
    with contextlib.redirect_stdout(io.StringIO()):
        import train_pertoken_detector as base  # noqa: E402

        cells, nat = base.load_pertoken_benchmark_sequences(base.resolve_default_natural_fasta(None), wave5_dir=Path(args.w5_dir))
        base.filter_wave3_near_nat_90(cells)
        seen = set(nat.seqs)
        for cd in cells.values():
            seen.update(cd.seqs)
        w55_pools = base.load_wave55_auxiliary_pool(Path(args.w55_dir), cells, holdout_frac=0.15, extra_seen=seen)
        syn_folds = base.per_cell_folds(cells, list(cells.keys()), n_folds=N_FOLDS, seed=base.SEED)
    clean_names = list(cells.keys())
    n_by_cell = Counter(wcell.tolist())
    assert all(len(w55_pools[c].eval_seqs) == n_by_cell[c] for c in w55_pools if n_by_cell[c]), \
        "W5.5 hold-out in the TSV is not the 15% group re-split of --w55-dir; sections 4-6 would be misaligned"
    seq_pb_eval = [cells[str(c)].seqs[int(li)] for c, li in zip(src, oof["local_idx"][~is_nat], strict=True)]
    seq_w55 = [w55_pools[str(c)].eval_seqs[int(li)] for c, li in zip(wcell, w55t["local_idx"], strict=True)]
    w55_mine = [(c, s) for c, wp in w55_pools.items() for s in wp.mine_seqs]
    w55_all = [(fp.stem[4:], s) for fp in sorted(Path(args.w55_dir).glob("*.fasta")) for _h, s in read_fasta(fp)]
    w6_dir = Path(args.w6_dir)
    w6 = [(fp.stem[3:], s) for fp in sorted(w6_dir.glob("*.fasta")) for _h, s in read_fasta(fp)] if w6_dir.is_dir() else []

    from grand_pooled_benchmark import extract_stratum  # noqa: E402

    # aux-natural pools: first = the pool the current run trained on, second = the previous run's
    if args.aux_pool:
        specs = list(args.aux_pool)
    elif args.ver == "v2_6":
        specs = ["v2.6=natural_aux_hardmine_v26.fasta", "v2.2-2.5=natural_aux_hardmine_pool.fasta"]
    else:
        cur_pool_file = HERE / f"natural_aux_hardmine_{args.ver.replace('_', '')}.fasta"
        others = sorted(fp.name for fp in HERE.glob("natural_aux_hardmine_*.fasta") if fp != cur_pool_file)
        specs = ([f"cur={cur_pool_file.name}"] if cur_pool_file.is_file() else []) + [f"{n}:ref={n}" for n in others]
        if not specs:
            print(f"[warn] no aux-natural pool found for --ver {args.ver}; pass --aux-pool NAME=PATH", flush=True)
    pools = []
    for spec in specs:
        nm, fn = spec.split("=", 1)
        fp = Path(fn)
        if not fp.is_absolute():
            fp = HERE / fn
        if fp.is_file():
            pools.append((nm, fp))
        else:
            rep(f"[warn] aux pool not found: {fp}")
    if "cur" not in M:
        pools = []

    # ------------------------------------------------------------------ 4
    if not pools:
        rep.banner("4. AUX-POOL RELATIVES SKIPPED (no pool FASTA found, or no --cur mode)")
    else:
        roles = [("PB_EVAL", str(c), cg, s) for c, cg, s in zip(src, cond_o, seq_pb_eval, strict=True)]
        roles += [("W55_HOLDOUT", str(c), cg, s) for c, cg, s in zip(wcell, wcond, seq_w55, strict=True)]
        roles += [("W55_MINE", c, w55_pools[c].conditioning, s) for c, s in w55_mine]
        roles += [("W6", c, "", s) for c, s in w6]
        qid: dict[str, int] = {}
        for r in roles:
            qid.setdefault(r[3], len(qid))
        queries = list(qid)
        targets, tags, tinfo = [], [], []
        for nm, fp in pools:
            for hdr, s in read_fasta(fp):
                targets.append(s)
                tags.append(nm)
                tinfo.append((extract_stratum(hdr), nm))
        best, best_t = mmseqs_best(mmseqs, queries, targets, tags, work, "aux", min_id="0.2", evalue="1e-3", cov="0.5",
                                   cov_mode="2", max_seqs=50, threads=args.threads)
        cur_pool, prev_pool = pools[0][0], (pools[1][0] if len(pools) > 1 else pools[0][0])
        rep.banner("4a. EVAL / TRAINING SYNTHETICS WITH A NATURAL RELATIVE IN EACH TRAINING AUX-NATURAL POOL "
                   "(MMseqs2 -s 7.5, e<=1e-3, >=50% query coverage)")
        rep(f"{'split':13s} {'cond':10s} {'N':>6s} | " + " | ".join(f" {nm}: >=30%   >=50%   >=70%" for nm, _ in pools))
        for split in ("PB_EVAL", "W55_HOLDOUT", "W55_MINE", "W6"):
            for cg in sorted({r[2] for r in roles if r[0] == split}):
                qs = [qid[r[3]] for r in roles if r[0] == split and r[2] == cg]
                line = f"{split:13s} {cg or 'n/a':10s} {len(qs):6d} |"
                for nm, _ in pools:
                    v = best[nm][qs]
                    line += f" {100*np.mean(v >= 0.3):8.1f}% {100*np.mean(v >= 0.5):6.1f}% {100*np.mean(v >= 0.7):6.1f}% |"
                rep(line)
        rep("4b. per-cell share with a >=50% relative in the CURRENT pool, and which stratum of that pool supplies them")
        for split, cell_list in (("W55_HOLDOUT", cells_w), ("PB_EVAL", cells_pb)):
            for c in cell_list:
                qs = [qid[r[3]] for r in roles if r[0] == split and r[1] == c]
                close = [q for q in qs if best[cur_pool][q] >= 0.5]
                st = Counter(tinfo[int(best_t[cur_pool][q])][0] for q in close)
                rep(f"    {split:13s} {c:24s} N={len(qs):4d}  >=50%: {100*len(close)/len(qs):5.1f}%   " + ", ".join(f"{k}={v}" for k, v in sorted(st.items(), key=lambda kv: -kv[1])))

        def binned(title, mask, logits_by, qsel, key):
            rep("-" * 118)
            rep(title)
            rep(f"{'max identity to pool':18s} {'N':>5s} | " + " | ".join(f"{label[k]:>30s}" for k in logits_by) + f" | {'prev-only':>8s} {'cur-only':>8s} {'p':>8s}")
            idv = best[key][qsel]
            for lo, hi in zip(ID_EDGES[:-1], ID_EDGES[1:]):
                mk = mask & (idv >= lo) & (idv < hi)
                if not mk.any():
                    continue
                t_ = {k: v[mk] > thr[k] for k, v in logits_by.items()}
                line = f"[{lo:4.2f},{hi:4.2f}){'':6s} {int(mk.sum()):5d} | " + " | ".join(f"{100*t_[k].mean():29.1f}%" for k in logits_by)
                if {"prev", "cur"} <= t_.keys():
                    ao, bo, p = mcnemar(t_["prev"], t_["cur"])
                    line += f" | {ao:8d} {bo:8d} {p:8.3g}"
                rep(line)

        rep("4c. TPR@1%Pool binned by identity to a training aux-natural pool.  If the prev->cur change is driven by family-matched naturals, "
            "the drop sits in the bins that HAVE a relative in the current pool and vanishes in the [0.00,0.20) bin.")
        for split, cg_of, lg_side in (("W55_HOLDOUT", wcond, 1), ("PB_EVAL", cond_o, 0)):
            qsel = np.array([qid[r[3]] for r in roles if r[0] == split])
            logits_by = {k: (M[k][lg_side] if lg_side == 1 else M[k][0][~is_nat]) for k in ("prev", "cur", "frozen") if k in M}
            for cg in CONDS:
                if not np.any(cg_of == cg):
                    continue
                binned(f"[{split}] {cg}: by identity to the CURRENT pool ({cur_pool})", cg_of == cg, logits_by, qsel, cur_pool)
                if len(pools) > 1:
                    binned(f"[{split}] {cg}: by identity to the PREVIOUS pool ({prev_pool})", cg_of == cg, logits_by, qsel, prev_pool)

    # ------------------------------------------------------------------ 5
    tseqs = [s for _c, s in w55_mine] + [s for _c, s in w6] + [s for c in clean_names for s in cells[c].seqs]
    ttags = (["W5.5 mine pool"] * len(w55_mine)) + (["Wave-6"] * len(w6)) + (["Part-B cells (all folds)"] * sum(len(cells[c].seqs) for c in clean_names))
    hb, _ = mmseqs_best(mmseqs, seq_w55, tseqs, ttags, work, "holdout_vs_train", min_id="0.25", evalue="1e-2", cov="0.8",
                        cov_mode="0", max_seqs=1000, threads=args.threads)
    hit = np.maximum.reduce(list(hb.values()))
    h25 = hit >= 0.25
    rep.banner("5. WAVE-5.5 HOLD-OUT vs ALL SYNTHETIC TRAINING POOLS (pipeline-default MMseqs2: -s 7.5 -e 1e-2 --max-seqs 1000, -c 0.8 --cov-mode 0); "
               "per model: TPR@1%Pool with no training relative -> with a >=25%-ID training relative")
    rep(f"  hold-out evaders with a >=25%-ID relative among the training synthetics: {int(h25.sum())}/{len(h25)} ({100*h25.mean():.1f}%)   >=50%: {100*np.mean(hit >= 0.5):.1f}%")
    rep(f"{'cell':24s} {'N':>5s} {'>=25%':>7s} | " + " | ".join(f"{label[k]: >34s}" for k in M) + " | closest relative lives in")
    for c in cells_w:
        mk = wcell == c
        line = f"{c:24s} {int(mk.sum()):5d} {100*np.mean(h25[mk]):6.1f}% |"
        for k, v in M.items():
            wl = v[1]
            line += f" {100*np.mean(wl[mk & ~h25] > thr[k]):13.1f}% -> {100*np.mean(wl[mk & h25] > thr[k]) if (mk & h25).any() else float('nan'):6.1f}%"
        cnt: Counter = Counter()
        for i in np.flatnonzero(mk & h25):
            tg_best = max(hb, key=lambda tg: hb[tg][i])
            cnt[tg_best] += 1
        rep(line + " | " + ", ".join(f"{k}={v}" for k, v in sorted(cnt.items(), key=lambda kv: -kv[1])))
    for k, v in M.items():
        a = np.mean([np.mean(v[1][idx_w[c]] > thr[k]) for c in cells_w])
        b = np.mean([np.mean(v[1][idx_w[c]][~h25[idx_w[c]]] > thr[k]) for c in cells_w])
        rep(f"  {label[k]:44s} W55 cell-balanced TPR@1%Pool: all {100*a:5.2f}%  ->  without those relatives {100*b:5.2f}%  ({100*(b-a):+.2f})")

    # ------------------------------------------------------------------ 6
    if w6:
        b6, _ = mmseqs_best(mmseqs, seq_pb_eval, [s for _c, s in w6] + [s for _c, s in w55_all], ["Wave-6"] * len(w6) + ["W5.5"] * len(w55_all),
                            work, "pbeval_vs_w6", min_id="0.25", evalue="1e-3", cov="0.8", cov_mode="2", max_seqs=50, threads=args.threads)
        tw = b6["Wave-6"] >= 0.25
        rep.banner("6. PART-B EVAL SEQUENCES WITH A >=25%-ID RELATIVE IN WAVE-6 (MMseqs2 -s 7.5, e<=1e-3, >=80% query coverage)")
        rep(f"{'cell':24s} {'N':>5s} {'W6 relative':>11s} | " + " | ".join(f"{label[k]: >30s}" for k in M))
        for c in cells_pb:
            mk = src == c
            line = f"{c:24s} {int(mk.sum()):5d} {100*np.mean(tw[mk]):10.1f}% |"
            for k, v in M.items():
                lg = v[0][~is_nat]
                line += f" {100*np.mean(lg[mk & ~tw] > thr[k]):13.1f}% -> {100*np.mean(lg[mk & tw] > thr[k]) if (mk & tw).any() else float('nan'):6.1f}%"
            rep(line)
        rep("  TPR@1%Pool by best Wave-6-relative identity (all cells):   " + " | ".join(f"{label[k]:>14s}" for k in M))
        for lo, hi in zip(TWIN_EDGES[:-1], TWIN_EDGES[1:]):
            mk = (b6["Wave-6"] >= lo) & (b6["Wave-6"] < hi)
            if mk.any():
                rep(f"    [{lo:4.2f},{hi:4.2f})  N={int(mk.sum()):5d}                                | " + " | ".join(f"{100*np.mean(v[0][~is_nat][mk] > thr[k]):13.1f}%" for k, v in M.items()))
    else:
        rep.banner("6. WAVE-6 RELATIVES SKIPPED (no --w6-dir FASTAs)")

    # ------------------------------------------------------------------ 7
    if not args.budgets_module:
        rep.banner("7. BUDGET REPRODUCTION SKIPPED (--budgets-module '')")
    else:
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                mod = __import__(args.budgets_module)
                seen2 = set(seen)
                for wp in w55_pools.values():
                    seen2.update(wp.mine_seqs)
                    seen2.update(wp.eval_seqs)
                w6_pools = mod.load_wave6_training_pool(w6_dir if w6 else None, cells=cells, cap_per_cell=0, extra_seen=seen2)
                off, cur = {}, len(nat.seqs)
                for name in clean_names:
                    off[name] = np.arange(cur, cur + len(cells[name].seqs))
                    cur += len(cells[name].seqs)
                tr_sub = {n: syn_folds[n][FOLD][0] for n in clean_names}
                anchor_g = base.sample_weighted_cell_indices(clean_names, cells, off, 0, np.random.RandomState(base.SEED + 7 * FOLD),
                                                              subset_indices=tr_sub, sampling_mode="tiered", n_folds=N_FOLDS)
                anchor_set = set(int(x) for x in anchor_g.tolist())
                anchor_counts = {c: int(sum(1 for li in tr_sub[c] if int(off[c][li]) in anchor_set)) for c in clean_names}
                budget_fn = getattr(mod, "compute_v27_syn_cell_budgets", None) or mod.compute_v26_syn_cell_budgets
                caps_dict = getattr(mod, "DEFAULT_V27_SYN_CELL_TOTAL_CAPS_FULL", None) or mod.DEFAULT_V26_SYN_CELL_TOTAL_CAPS_FULL
                w55_caps, w6_caps = budget_fn(
                    w55_avail_by_cell={c: len(w55_pools[c].mine_seqs) for c in w55_pools},
                    w6_avail_by_cell={c: len(w6_pools[c].mine_seqs) for c in w6_pools},
                    anchor_counts_by_cell=anchor_counts, fold_scale=(N_FOLDS - 1) / N_FOLDS,
                    total_caps_full=caps_dict, w55_oob_frac=0.06, w6_cli_cap_per_cell=0)
            rep.banner(f"7. FOLD-{FOLD} SYNTHETIC BUDGET PER CELL AS CONFIGURED (tiered caps; the TOTAL row should equal the run log's `w55_syn=` / `w6_syn=`)")
            rep(f"{'cell':24s} {'PB train':>8s} {'anchor':>6s} {'PB unused':>9s} | {'W5.5 avail':>10s} {'W5.5 cap':>8s} | {'W6 avail':>8s} {'W6 cap':>6s} | {'legacy W5.5 cap':>15s} | legacy anchor+W5.5 -> this run anchor+W5.5+W6")
            tot: Counter = Counter()
            caps55 = {c: cap for _f, c, cap in base.WAVE55_AUX_SPECS}
            for c in clean_names:
                a = anchor_counts[c]
                w55a = len(w55_pools[c].mine_seqs) if c in w55_pools else 0
                w6a = len(w6_pools[c].mine_seqs) if c in w6_pools else 0
                c55, c6 = int(w55_caps.get(c, 0)), int(w6_caps.get(c, 0))
                p55 = int(round(caps55.get(c, 0) * (N_FOLDS - 1) / N_FOLDS))
                for k, val in (("anchor", a), ("c55", c55), ("c6", c6), ("u55", w55a - c55), ("u6", w6a - c6), ("a55", w55a), ("a6", w6a), ("pbtr", len(tr_sub[c]))):
                    tot[k] += val
                rep(f"{c:24s} {len(tr_sub[c]):8d} {a:6d} {len(tr_sub[c]) - a:9d} | {w55a:10d} {c55:8d} | {w6a:8d} {c6:6d} | {p55:12d} | {a + p55:8d} -> {a + c55 + c6:8d}")
            rep(f"{'TOTAL':24s} {tot['pbtr']:8d} {tot['anchor']:6d} {tot['pbtr'] - tot['anchor']:9d} | {tot['a55']:10d} {tot['c55']:8d} | {tot['a6']:8d} {tot['c6']:6d} |")
            rep(f"  hard evaders available but left unused by the caps: W5.5 {tot['u55']} of {tot['a55']}, Wave-6 {tot['u6']} of {tot['a6']}")
        except Exception as e:  # noqa: BLE001
            rep.banner(f"7. BUDGET REPRODUCTION SKIPPED ({type(e).__name__}: {e})")

    # ------------------------------------------------------------------ 8
    if "frozen" in M and "cur" in M:
        rep.banner("8. LORA WINNER vs THE FROZEN HEAD TRAINED ON THE SAME DATA (paired; does the LoRA stage earn its GPU time?)")
        rep(f"{'split':8s} {'cond':10s} {'N':>5s} | {'LoRA':>7s} {'frozen':>7s} {'delta':>7s} | {'LoRA-only':>9s} {'frozen-only':>11s} {'p':>9s}")
        for name_, conds_, la, lb in (("Part-B", cond_o, M["cur"][0][~is_nat], M["frozen"][0][~is_nat]), ("W5.5", wcond, M["cur"][1], M["frozen"][1])):
            for cg in list(CONDS) + ["ALL"]:
                mk = np.ones(len(conds_), bool) if cg == "ALL" else (conds_ == cg)
                if not mk.any():
                    continue
                pa, pb_ = la[mk] > thr["cur"], lb[mk] > thr["frozen"]
                ao, bo, p = mcnemar(pa, pb_)
                rep(f"{name_:8s} {cg:10s} {int(mk.sum()):5d} | {100*pa.mean():6.1f}% {100*pb_.mean():6.1f}% {100*(pb_.mean()-pa.mean()):+6.1f} | {ao:9d} {bo:11d} {p:9.3g}")
    lora_modes = [m for m in avail if m.startswith("lora_")]
    if lora_modes:
        rep(f"  spread over all {len(lora_modes)} LoRA variants on this fold: PB CB@1%Pool "
            f"{100*min(np.mean(list(calc[x][1].values())) for x in lora_modes):.2f}% .. {100*max(np.mean(list(calc[x][1].values())) for x in lora_modes):.2f}%; "
            f"W55 CB TPR@1%Pool {100*min(np.mean(list(calc[x][2].values())) for x in lora_modes):.2f}% .. {100*max(np.mean(list(calc[x][2].values())) for x in lora_modes):.2f}%")

    # ------------------------------------------------------------------ 9
    nat_len, syn_len, w_len = oof["int_len"][is_nat], oof["int_len"][~is_nat], w55t["int_len"]
    rep.banner("9a. EVAL-NATURAL FPR AT THE POOLED 1% THRESHOLD BY LENGTH (int_len = residues seen by ESM-2); a length confound shows as FPR that swings with L")
    rep(f"{'int_len bin':14s} {'N_nat':>6s} {'share':>7s} | " + " | ".join(f"{label[k]:>22s}" for k in M))
    for lo, hi in zip(LEN_EDGES[:-1], LEN_EDGES[1:]):
        mk = (nat_len >= lo) & (nat_len < hi)
        rep(f"[{lo:3d},{hi:3d})      {int(mk.sum()):6d} {100*np.mean(mk):6.1f}% | " + " | ".join(f"{100*np.mean(v[0][is_nat][mk] > thr[k]):21.2f}%" for k, v in M.items()))
    rep("9b. TPR@1%Pool by length bin and conditioning group (TPR rising steeply with L for a group = short sequences from that group carry little signal)")
    for name_, lens, conds_ in (("Part-B", syn_len, cond_o), ("W5.5", w_len, wcond)):
        for k in (x for x in ("prev", "cur", "frozen") if x in M):
            lg = M[k][0][~is_nat] if name_ == "Part-B" else M[k][1]
            for cg in CONDS:
                line = f"    {name_:7s} {label[k]:28s} {cg:10s}"
                for lo, hi in zip(LEN_EDGES[:-1], LEN_EDGES[1:]):
                    mk = (conds_ == cg) & (lens >= lo) & (lens < hi)
                    line += f" | [{lo}-{hi}) n={int(mk.sum()):4d}: {100*np.mean(lg[mk] > thr[k]) if mk.any() else float('nan'):4.0f}%"
                rep(line)
    rep("9c. natural length distributions (aa):")
    L = np.array([len(s) for s in nat.seqs])
    L = L[(L >= 50) & (L <= 500)]
    rep(f"      {'12k benchmark naturals':40s} n={len(L):5d} median={np.median(L):5.0f} IQR=({np.percentile(L, 25):.0f},{np.percentile(L, 75):.0f}) mean={L.mean():6.1f}")
    by_pool: dict[str, list] = {}
    for nm, fp in pools:
        for hdr, s in read_fasta(fp):
            key = f"aux pool {nm}" + (f": {extract_stratum(hdr)}" if nm == pools[0][0] else "")
            by_pool.setdefault(key, []).append(len(s))
    for key, v in by_pool.items():
        v_ = np.array([x for x in v if 50 <= x <= 500])
        rep(f"      {key:40s} n={len(v_):5d} median={np.median(v_):5.0f} IQR=({np.percentile(v_, 25):.0f},{np.percentile(v_, 75):.0f}) mean={v_.mean():6.1f}")

    # ------------------------------------------------------------------ 10
    rep.banner("10. SIMPLE LOGIT ENSEMBLES OF THE SAVED MODES (no retraining; each distinct backbone/LoRA state costs one ESM-2 forward pass)")
    if ens:
        rep(f"{'ensemble':40s} {'PB CB AUROC':>11s} {'PB CB@1%Pool':>12s} {'W55 CB AUROC':>12s} {'W55 CB TPR@1%P':>14s}")
        for k, (lg, wl) in ens.items():
            _t, pp, pw, ap, aw = metrics(lg, wl)
            rep(f"{k:40s} {ap:11.3f} {100*np.mean(list(pp.values())):11.2f}% {aw:12.3f} {100*np.mean(list(pw.values())):13.2f}%")
    else:
        rep("  (needs --cur plus --prev and/or --frozen)")

    rep.save()
    print(f"[done] MMseqs2 scratch left in {work}", flush=True)


if __name__ == "__main__":
    main()
