#!/usr/bin/env python3
"""Paired comparison of saved detector modes on the Part-B eval folds and the Wave-5.5 hold-out.

Answers "is mode A better than mode B on the same eval sequences, and by more than eval sampling noise?"
for any two `logit_<mode>` columns of a run's TSVs, or of two runs' TSVs. No GPU, no network; needs only the
repo + numpy/scikit-learn.

Usage (relative paths are resolved as given if they exist, else relative to round2/):

    # both modes in the same run
    .venv/bin/python round2/compare_modes_paired.py --ver v2_7 \
        --pairs v27_lora_r16_qkv_ffn:v27_lora_r16_qkv v27_lora_r16_qkv:v27_head16_ens \
        --report round2/lora_arm_review/example.txt

    # A from one run, B from another (rows are matched on kind+global_idx, so file order may differ)
    .venv/bin/python round2/compare_modes_paired.py --oof A/oof_predictions_a.tsv --oof-b B/oof_predictions_b.tsv \
        --pairs v27_head16_ens:v26_head16_frozen

    --ver            selects round2/oof_predictions_<ver>.tsv + wave55_stress_predictions_<ver>.tsv
    --oof / --w55    explicit TSV paths (e.g. an ablation directory) instead of --ver
    --oof-b / --w55-b  the run that B's modes come from (default: the same run as A)
    --no-w55          ignore Wave-5.5 files on both sides (Part-B only; use when the two runs hold out different fold counts)
    --pairs          A:B, repeatable. A mode may be an average of modes: avg(mode1,mode2,...)
    --table          extra A-side modes for the summary table only
    --folds          restrict to these eval folds (default: all in the TSV)
    --boot           bootstrap repetitions (default 2000)

A missing Wave-5.5 file (v2.1, v2.2) is fine: the comparison is Part-B only.

Metrics (same definitions as the trainers' reports):
  * per Part-B cell and fold: pAUC@2% (scikit-learn, McClish-standardised) of the cell's eval synthetics against that
    fold's eval naturals, and TPR at that fold's pooled 99th-percentile natural logit; unweighted mean over cells.
  * Wave-5.5 hold-out, clean (<25%-ID) evaders only: the same two metrics per hold-out cell against each fold's
    naturals in turn, then mean over cells and folds. The hold-out logits stored in a TSV are averaged over every
    fold's model in that run, so this is a fold-ensemble number: comparing it across runs is like-for-like only
    when both average the same number of folds. Part-B logits are per fold.

Bootstrap: resamples eval naturals within each fold and eval synthetics / hold-out evaders within each cell,
using the SAME resamples for both modes, so the difference is paired. It measures eval sampling noise for the
trained models on disk; it does not cover retraining (seed) variance. Each mode's bootstrap mean is printed next
to its point estimate; if the two disagree the resampling is wrong, not the models.

Written 2026-11-24 for the v2.7 LoRA-arm review (FFN vs QKV vs frozen heads; v2.4-v2.7) and the follow-up on what
had actually worked since v2.1.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MAX_FPR = 0.02
CONDS = ("homolog", "uncond", "structure", "ec_tag")
ALL_METRICS = (("pb_pa", "PB pAUC2 (all cells)", "pb_pa", 1.0), ("pb_tpr", "PB TPR@1% (all cells)", "pb_tpr", 100.0),
               ("lg_pa", "PB pAUC2 (large cells)", "pb_pa", 1.0), ("w_pa", "W55c pAUC2", "w_pa", 1.0),
               ("w_tpr", "W55c TPR@1%", "w_tpr", 100.0))


def read_tsv(p: Path) -> dict[str, list[str]]:
    with open(p, newline="") as f:
        r = csv.reader(f, delimiter="\t")
        hdr = next(r)
        cols: dict[str, list[str]] = {h: [] for h in hdr}
        for row in r:
            for h, v in zip(hdr, row, strict=True):
                cols[h].append(v)
    return cols


_TSV_CACHE: dict[Path, dict] = {}


def read_tsv_cached(p: Path) -> dict:
    if p not in _TSV_CACHE:
        _TSV_CACHE[p] = read_tsv(p)
    return _TSV_CACHE[p]


def pauc2(nat_asc: np.ndarray, syn_asc: np.ndarray, max_fpr: float = MAX_FPR) -> float:
    """sklearn.metrics.roc_auc_score(y, s, max_fpr) for ascending-sorted score arrays (exact ROC, no resampling)."""
    N, n = len(nat_asc), len(syn_asc)
    k = N - int(np.floor(max_fpr * N))
    j = k - 1
    while j > 0 and nat_asc[j] == nat_asc[j + 1]:
        j -= 1
    thr_hi = nat_asc[j:]
    thr = np.union1d(thr_hi, syn_asc[np.searchsorted(syn_asc, thr_hi[0], side="left"):])[::-1]  # descending, like roc_curve
    fpr = np.r_[0.0, (N - np.searchsorted(nat_asc, thr, side="left")) / N]
    tpr = np.r_[0.0, (n - np.searchsorted(syn_asc, thr, side="left")) / n]
    stop = int(np.searchsorted(fpr, max_fpr, "right"))
    if fpr[stop - 1] < max_fpr < fpr[stop]:
        tpr = np.r_[tpr[:stop], np.interp(max_fpr, [fpr[stop - 1], fpr[stop]], [tpr[stop - 1], tpr[stop]])]
        fpr = np.r_[fpr[:stop], max_fpr]
    else:
        fpr, tpr = fpr[:stop], tpr[:stop]
    pa = float(np.trapezoid(tpr, fpr))
    return 0.5 * (1 + (pa - 0.5 * max_fpr ** 2) / (max_fpr - 0.5 * max_fpr ** 2))


def is_avg(mode: str) -> bool:
    return mode.startswith("avg(") and mode.endswith(")")


def avg_parts(mode: str) -> list[str]:
    return [m.strip() for m in mode[4:-1].split(",")]


class Run:
    def __init__(self, oof_p: Path, w55_p: Path | None, manifest: Path | None, folds: list[int] | None):
        oof = read_tsv(oof_p)
        self.oof_p, self.w55_p = oof_p, w55_p
        all_folds = sorted({int(x) for x in oof["fold"]})
        self.folds = [f for f in all_folds if folds is None or f in folds]
        self.n_rows = len(oof["kind"])
        _all_keys = list(zip(oof["kind"], oof["global_idx"], strict=True))
        assert len(set(_all_keys)) == len(_all_keys), f"kind+global_idx is not unique in {oof_p}"
        _fold_all = np.array([int(x) for x in oof["fold"]])
        self.oof_sel = np.flatnonzero(np.isin(_fold_all, self.folds))
        self.oof_keys = [_all_keys[i] for i in self.oof_sel]  # only the selected folds

        is_nat = np.array(oof["kind"]) == "natural"
        fold = np.array(oof["fold"]).astype(int)
        self.nat_idx = {f: np.flatnonzero(is_nat & (fold == f)) for f in self.folds}
        src_arr, cond_arr = np.array(oof["source"]), np.array(oof["conditioning"])
        self.pb_cells: list[str] = sorted(set(src_arr[~is_nat].tolist()))
        self.pb_cond = {c: cond_arr[np.flatnonzero(src_arr == c)[0]] for c in self.pb_cells}
        self.pb_idx = {f: {c: np.flatnonzero((~is_nat) & (fold == f) & (src_arr == c)) for c in self.pb_cells} for f in self.folds}
        for f in self.folds:
            for c in self.pb_cells:
                assert len(self.pb_idx[f][c]) > 0, f"cell {c} has no eval sequences in fold {f}"
        self.large_cells = [c for c in self.pb_cells if min(len(self.pb_idx[f][c]) for f in self.folds) >= 80]
        self.small_cells = [c for c in self.pb_cells if c not in self.large_cells]
        self.syn_rows = {f: np.concatenate([self.pb_idx[f][c] for c in self.pb_cells]) for f in self.folds}

        self.w55_cells: list[str] = []
        self.w55_idx: dict[str, np.ndarray] = {}
        self.w55_keys: list[tuple] = []
        if w55_p is not None:
            w55 = read_tsv(w55_p)
            wcell = np.array(w55["cell"])
            self.w55_keys = list(zip(w55["cell"], w55["global_idx"], strict=True))
            assert len(set(self.w55_keys)) == len(self.w55_keys), f"cell+global_idx is not unique in {w55_p}"
            self.w55_cells = sorted(set(wcell.tolist()))
            self.w55_cond = {c: w55["conditioning"][int(np.flatnonzero(wcell == c)[0])] for c in self.w55_cells}
            if "is_clean_lt25_cov80" in w55:
                clean = np.array(w55["is_clean_lt25_cov80"]).astype(int) == 1
            else:
                assert manifest is not None and manifest.is_file(), "no clean-mask column and no manifest"
                man = read_tsv(manifest)
                key = {(c, int(li)): int(cl) for c, li, cl in zip(man["cell"], man["local_idx"], man["is_clean_lt25_cov80"], strict=True)}
                clean = np.array([key[(c, int(li))] == 1 for c, li in zip(w55["cell"], w55["local_idx"], strict=True)])
            self.w55_idx = {c: np.flatnonzero((wcell == c) & clean) for c in self.w55_cells}
            assert all(len(v) > 0 for v in self.w55_idx.values())

        self._cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self._mode_folds: dict[str, list[int]] = {}

    @property
    def avail(self) -> list[str]:
        oof = read_tsv_cached(self.oof_p)
        ms = [h[len("logit_"):] for h in oof if h.startswith("logit_")]
        if self.w55_p is None:
            return ms
        w55 = read_tsv_cached(self.w55_p)
        return [m for m in ms if ("ens_logit_" + m) in w55]

    def mode_folds(self, mode: str, getter=None) -> list[int]:
        """Folds on which `mode` has finite logits (reference modes imported from single-fold runs are NaN elsewhere)."""
        key = (mode, id(getter))
        if key not in self._mode_folds:
            if is_avg(mode):
                fs: list[int] | None = None
                for m in avg_parts(mode):
                    mf = self.mode_folds(m, getter)
                    fs = list(mf) if fs is None else [f for f in fs if f in mf]
                self._mode_folds[key] = sorted(fs or [])
            else:
                L = (getter or self.logits)(mode)
                ok = lambda rows: np.isfinite(L[0][rows]).all()  # noqa: E731
                self._mode_folds[key] = [
                    f for f in self.folds
                    if ok(self.syn_rows[f]) and ok(self.nat_idx[f]) and (not self.w55_cells or np.isfinite(L[1]).all())
                ]
        return self._mode_folds[key]

    def logits(self, mode: str) -> tuple[np.ndarray, np.ndarray]:
        if mode in self._cache:
            return self._cache[mode]
        if is_avg(mode):
            parts = [self.logits(m) for m in avg_parts(mode)]
            out = tuple(np.mean([p[i] for p in parts], axis=0) for i in (0, 1))
        else:
            if mode not in self.avail:
                raise SystemExit(f"mode {mode!r} not in {self.oof_p.name}/{self.w55_p.name if self.w55_p else '-'}; available: {self.avail}")
            oof = read_tsv_cached(self.oof_p)
            L_pb = np.array(oof["logit_" + mode], dtype=np.float64)
            L_w55 = np.array(read_tsv_cached(self.w55_p)["ens_logit_" + mode], dtype=np.float64) if self.w55_p is not None else np.empty(0)
            out = (L_pb, L_w55)
        self._cache[mode] = out
        return out


class Metrics:
    """Cell-by-fold values: dict fold -> array(n_cell). `L_pb` and `L_w55` are this run's row order."""

    def __init__(self, run: Run, L_pb: np.ndarray, L_w55: np.ndarray, folds: list[int], draw: dict | None = None):
        self.pb_pa: dict[int, np.ndarray] = {}
        self.pb_tpr: dict[int, np.ndarray] = {}
        self.w_pa: dict[int, np.ndarray] = {}
        self.w_tpr: dict[int, np.ndarray] = {}
        for f in folds:
            ni = run.nat_idx[f] if draw is None else run.nat_idx[f][draw["nat"][f]]
            ln = L_pb[ni]
            nat = np.sort(ln)
            thr = float(np.quantile(ln, 0.99))
            pb_pa, pb_tpr = np.zeros(len(run.pb_cells)), np.zeros(len(run.pb_cells))
            w_pa, w_tpr = np.zeros(len(run.w55_cells)), np.zeros(len(run.w55_cells))
            for ci, c in enumerate(run.pb_cells):
                si = run.pb_idx[f][c] if draw is None else run.pb_idx[f][c][draw["pb"][f][c]]
                ls = L_pb[si]
                pb_pa[ci] = pauc2(nat, np.sort(ls))
                pb_tpr[ci] = np.mean(ls > thr)
            for ci, c in enumerate(run.w55_cells):
                wi = run.w55_idx[c] if draw is None else run.w55_idx[c][draw["w"][c]]
                ls = L_w55[wi]
                w_pa[ci] = pauc2(nat, np.sort(ls))
                w_tpr[ci] = np.mean(ls > thr)
            self.pb_pa[f], self.pb_tpr[f], self.w_pa[f], self.w_tpr[f] = pb_pa, pb_tpr, w_pa, w_tpr


def fmt_ci(d: np.ndarray, scale: float = 1.0) -> str:
    lo, hi = np.percentile(d, [2.5, 97.5])
    return f"{scale*np.mean(d):+7.3f} [{scale*lo:+7.3f}, {scale*hi:+7.3f}] P(A>B)={np.mean(d > 0):.3f}"


def align(keys_a: list[tuple], keys_b: list[tuple], what: str) -> np.ndarray:
    """For every row of A, the index of the same sequence in B."""
    pos = {k: i for i, k in enumerate(keys_b)}
    missing = [k for k in keys_a if k not in pos]
    if missing:
        raise SystemExit(f"{what}: {len(missing)} of {len(keys_a)} rows of the A file have no counterpart in the B file, e.g. {missing[:3]}")
    return np.array([pos[k] for k in keys_a], dtype=np.int64)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ver", default="v2_7")
    ap.add_argument("--oof", default=None)
    ap.add_argument("--w55", default=None)
    ap.add_argument("--oof-b", default=None, help="OOF TSV of the run that B-side modes come from (default: same as A)")
    ap.add_argument("--w55-b", default=None, help="Wave-5.5 TSV of the B run (default: the sibling file next to --oof-b, if present)")
    ap.add_argument("--no-w55", action="store_true", help="ignore any Wave-5.5 file on both sides (Part-B only)")
    ap.add_argument("--manifest", default=str(HERE / "w55_holdout_clean_manifest.tsv"))
    ap.add_argument("--pairs", action="append", default=[], metavar="A:B")
    ap.add_argument("--table", action="append", default=[], metavar="MODE", help="extra A-side modes for the summary table only")
    ap.add_argument("--folds", default=None, help="e.g. 0 or 0,1")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--report", default=None, help="output path ('' = stdout)")
    a = ap.parse_args()

    def resolve(p: str | Path) -> Path:
        """relative paths: as given if that file/dir exists, else relative to round2/"""
        q = Path(p)
        if q.is_absolute() or q.exists() or (q.suffix and q.parent.is_dir()):
            return q
        return HERE / q

    def sibling_w55(oof: Path) -> Path | None:
        w = oof.with_name(oof.name.replace("oof_predictions", "wave55_stress_predictions"))
        return w if w.is_file() else None

    oof_p = resolve(a.oof) if a.oof else HERE / f"oof_predictions_{a.ver}.tsv"
    w55_p = (resolve(a.w55) if a.w55 else sibling_w55(oof_p))
    folds = [int(x) for x in a.folds.split(",")] if a.folds else None
    manifest = resolve(a.manifest)
    run = Run(oof_p, w55_p, manifest, folds)
    pairs = [tuple(x.split(":", 1)) for x in a.pairs]

    # B-side logits, in the A file's row order
    src_b = oof_p
    get_b = run.logits
    if a.oof_b:
        oof_b = resolve(a.oof_b)
        w55_b = None if a.no_w55 else (resolve(a.w55_b) if a.w55_b else sibling_w55(oof_b))
        run_b = Run(oof_b, w55_b, manifest, folds)
        perm_sel = align(run.oof_keys, run_b.oof_keys, "Part-B")  # per selected A row -> row in B
        perm_pb = np.full(run.n_rows, -1, dtype=np.int64)
        perm_pb[run.oof_sel] = perm_sel
        perm_w = align(run.w55_keys, run_b.w55_keys, "hold-out") if run.w55_cells else None
        if run.w55_cells and w55_b is None:
            raise SystemExit(f"{oof_b.name}: A has a Wave-5.5 file but B does not; give --w55-b or drop --w55 on A")
        cache_b: dict[str, tuple[np.ndarray, np.ndarray]] = {}

        def get_b(mode: str) -> tuple[np.ndarray, np.ndarray]:
            if mode not in cache_b:
                if is_avg(mode):
                    parts = [get_b(m) for m in avg_parts(mode)]
                    cache_b[mode] = tuple(np.mean([p[i] for p in parts], axis=0) for i in (0, 1))
                else:
                    L = run_b.logits(mode)
                    L_pb = np.where(perm_pb >= 0, L[0][np.clip(perm_pb, 0, None)], np.nan)  # rows outside the selected folds are unused
                    cache_b[mode] = (L_pb, L[1][perm_w] if perm_w is not None else L[1])
            return cache_b[mode]

        src_b = oof_b
    cross = bool(a.oof_b)
    getter = {("A", m): run.logits for m in list(dict.fromkeys([x for x, _ in pairs] + list(a.table)))}
    getter.update({("B", m): get_b for m in [y for _, y in pairs]})
    mf = {k: run.mode_folds(k[1], g) for k, g in getter.items()}
    dead = [f"{s}:{m}" for (s, m), fs in mf.items() if not fs]
    if dead:
        raise SystemExit(f"no fold with finite logits for: {dead}")

    has_w = bool(run.w55_cells)
    metrics = [x for x in ALL_METRICS if has_w or x[0] in ("pb_pa", "pb_tpr", "lg_pa")]
    out: list[str] = []
    P = out.append
    P("=" * 132)
    P(f"PAIRED MODE COMPARISON   A-side file: {oof_p.name}" + (f"   B-side file: {src_b.name} (rows matched on sequence id)" if cross else "   (B from the same file)"))
    P("=" * 132)
    P(f"  folds {run.folds} | {len(run.pb_cells)} Part-B cells, of which {len(run.small_cells)} have <80 eval seqs per fold "
      f"({100*len(run.small_cells)/len(run.pb_cells):.0f}% of the cell-balanced weight, {', '.join(run.small_cells)}) | "
      + (f"{len(run.w55_cells)} hold-out cells, {sum(len(v) for v in run.w55_idx.values())} clean evaders" if has_w else "no Wave-5.5 hold-out file: Part-B only")
      + f" | bootstrap {a.boot} reps")
    P("  PB = Part-B eval; LgN = Part-B cells with >=80 eval seqs per fold; W55c = clean (<25%-ID) Wave-5.5 hold-out.")
    P("  Deltas are A - B on identical eval sequences and identical bootstrap resamples. The bootstrap covers eval sampling noise for")
    P("  the trained models on disk only, NOT retraining (seed) variance.")
    if has_w:
        P("  W55c note: the hold-out logits stored in a TSV are averaged over every fold's model in that run, so W55c is a fold-ensemble")
        P("  number with no per-fold split, and a W55c comparison between two different runs is like-for-like only if both average the")
        P("  same number of folds. Part-B logits are per fold.")

    lg = np.array([run.pb_cells.index(c) for c in run.large_cells])
    table_modes = list(dict.fromkeys([x for x, _ in pairs] + list(a.table)))
    point = {k: Metrics(run, *g(k[1]), mf[k]) for k, g in getter.items()}

    def pm(t: Metrics, k: str, fs: list[int], idx: np.ndarray | None = None) -> float:
        return float(np.mean([(getattr(t, k)[f] if idx is None else getattr(t, k)[f][idx]) for f in fs]))

    P("")
    P("1. SINGLE-MODE POINT ESTIMATES (check against the run's report)")
    cols = [x for x in metrics if x[0] != "lg_pa"] + [x for x in metrics if x[0] == "lg_pa"]
    P(f"{'mode':44s} {'folds':>5s} " + " ".join(f"{x[1].split(' (')[0].replace('PB ', 'PB '):>10s}" for x in cols)
      + " | PB pAUC2 per fold" + (" | W55c pAUC2 per fold" if has_w else ""))
    for m in table_modes:
        t, fs = point[("A", m)], mf[("A", m)]
        vals = []
        for k, _, src_k, sc in cols:
            v = pm(t, src_k, fs, lg if k == "lg_pa" else None)
            vals.append(f"{100*v:9.2f}%" if sc > 1 else f"{v:10.4f}")
        P(f"{m:44s} {''.join(str(f) for f in fs):>5s} " + " ".join(vals) + " | " + " ".join(f"{t.pb_pa[f].mean():.4f}" for f in fs)
          + (" | " + " ".join(f"{t.w_pa[f].mean():.4f}" for f in fs) if has_w else ""))

    if len(table_modes) > 1:
        syn_all = np.concatenate([run.pb_idx[f][c] for f in run.folds for c in run.pb_cells])
        w_all = np.concatenate([run.w55_idx[c] for c in run.w55_cells]) if has_w else np.empty(0, dtype=np.int64)
        P("")
        P("2. PEARSON CORRELATION OF LOGITS between A-side modes" + (" (upper right: Part-B eval synthetics; lower left: clean hold-out evaders)" if has_w else " (Part-B eval synthetics)"))
        P(" " * 30 + "".join(f"{i:>7d}" for i in range(len(table_modes))))
        for i, mi in enumerate(table_modes):
            row = f"{i:>2d} {mi[:27]:27s}"
            for j, mj in enumerate(table_modes):
                if i == j:
                    row += f"{'-':>7s}"
                elif j > i or not has_w:
                    row += f"{np.corrcoef(run.logits(mi)[0][syn_all], run.logits(mj)[0][syn_all])[0, 1]:7.3f}"
                else:
                    row += f"{np.corrcoef(run.logits(mi)[1][w_all], run.logits(mj)[1][w_all])[0, 1]:7.3f}"
            P(row)

    if not pairs:
        return _emit(out, a.report, resolve)

    rng = np.random.RandomState(0)
    nb = int(a.boot)
    pb_cond = np.array([run.pb_cond[c] for c in run.pb_cells])
    lg_mask = np.array([c in run.large_cells for c in run.pb_cells])
    w_cond = np.array([run.w55_cond[c] for c in run.w55_cells])
    keys = list(getter)
    boot = {k: {m[0]: {f: np.zeros(nb) for f in mf[k]} for m in metrics} for k in keys}
    bcond = {k: ({"pb": {g: {f: np.full(nb, np.nan) for f in mf[k]} for g in CONDS},
                  "w": {g: {f: np.full(nb, np.nan) for f in mf[k]} for g in CONDS}}) for k in keys}
    for b in range(nb):
        draw = {
            "nat": {f: rng.randint(0, len(run.nat_idx[f]), len(run.nat_idx[f])) for f in run.folds},
            "pb": {f: {c: rng.randint(0, len(run.pb_idx[f][c]), len(run.pb_idx[f][c])) for c in run.pb_cells} for f in run.folds},
            "w": {c: rng.randint(0, len(run.w55_idx[c]), len(run.w55_idx[c])) for c in run.w55_cells},
        }
        for k in keys:
            t = Metrics(run, *getter[k](k[1]), mf[k], draw)
            for f in mf[k]:
                boot[k]["pb_pa"][f][b] = t.pb_pa[f].mean()
                boot[k]["pb_tpr"][f][b] = t.pb_tpr[f].mean()
                boot[k]["lg_pa"][f][b] = t.pb_pa[f][lg_mask].mean()
                for g in CONDS:
                    mk = pb_cond == g
                    if mk.any():
                        bcond[k]["pb"][g][f][b] = t.pb_pa[f][mk].mean()
                if has_w:
                    boot[k]["w_pa"][f][b] = t.w_pa[f].mean()
                    boot[k]["w_tpr"][f][b] = t.w_tpr[f].mean()
                    for g in CONDS:
                        mk = w_cond == g
                        if mk.any():
                            bcond[k]["w"][g][f][b] = t.w_tpr[f][mk].mean()

    def fdelta(kA, kB, kind, fs: list[int]):
        return np.mean([boot[kA][kind][f] - boot[kB][kind][f] for f in fs], axis=0)

    P("")
    P("3. PAIRED COMPARISONS")
    for A, B in pairs:
        kA, kB = ("A", A), ("B", B)
        fs = sorted(set(mf[kA]) & set(mf[kB]))
        if not fs:
            P(f"\n[A = {A} | B = {B}] skipped: no fold where both have logits (A {mf[kA]}, B {mf[kB]})")
            continue
        ta, tb = point[kA], point[kB]
        P("-" * 132)
        P(f"A = {A}\nB = {B}      (compared on folds {fs})")
        P(f"{'metric':24s} {'A [boot]':>17s} {'B [boot]':>17s} | {'delta A-B':>9s}  95% CI                  P(A>B)   | point delta")
        for k, nm, src_k, sc in metrics:
            idx = lg if k == "lg_pa" else None
            ba_ = sc * np.mean([boot[kA][k][f] for f in fs])
            bb_ = sc * np.mean([boot[kB][k][f] for f in fs])
            u = "%" if sc > 1 else " "
            P(f"{nm:24s} {sc*pm(ta,src_k,fs,idx):7.3f}{u} [{ba_:7.3f}] {sc*pm(tb,src_k,fs,idx):7.3f}{u} [{bb_:7.3f}] | "
              f"{fmt_ci(fdelta(kA,kB,k,fs), sc)} | point {sc*(pm(ta,src_k,fs,idx) - pm(tb,src_k,fs,idx)):+7.3f}")
        for k, nm, _, sc in metrics:
            if len(fs) > 1 and k not in ("w_pa", "w_tpr"):  # hold-out logits are averaged over folds: no per-fold split
                P(f"  {'per fold, ' + nm:33s}" + "   ".join(
                    f"F{f}: {fmt_ci(boot[kA][k][f] - boot[kB][k][f], sc)}" for f in fs))
        for g in CONDS:
            mk = pb_cond == g
            if not mk.any():
                continue
            ca = np.mean([ta.pb_pa[f][mk].mean() for f in fs])
            cb = np.mean([tb.pb_pa[f][mk].mean() for f in fs])
            ta_ = 100 * np.mean([ta.pb_tpr[f][mk].mean() for f in fs])
            tb_ = 100 * np.mean([tb.pb_tpr[f][mk].mean() for f in fs])
            n_f = "/".join(str(sum(len(run.pb_idx[f][c]) for c in np.array(run.pb_cells)[mk])) for f in fs[:1])
            P(f"  PB {g:9s} ({int(mk.sum()):2d} cells, N={n_f}/fold): pAUC2 A {ca:.4f} B {cb:.4f} | {fmt_ci(np.nanmean([bcond[kA]['pb'][g][f] - bcond[kB]['pb'][g][f] for f in fs], axis=0))}"
              f" | TPR@1% A {ta_:5.1f}% B {tb_:5.1f}% ({ta_-tb_:+5.1f})")
        if has_w:
            for g in CONDS:
                mk = w_cond == g
                if mk.any():
                    ta_ = 100 * np.mean([ta.w_tpr[f][mk].mean() for f in fs])
                    tb_ = 100 * np.mean([tb.w_tpr[f][mk].mean() for f in fs])
                    P(f"  W55c {g:9s} ({int(mk.sum()):2d} hold-out cells): TPR@1% A {ta_:5.1f}% B {tb_:5.1f}% | "
                      f"{fmt_ci(np.nanmean([bcond[kA]['w'][g][f] - bcond[kB]['w'][g][f] for f in fs], axis=0), 100.0)}")
        dc = np.mean([ta.pb_pa[f] - tb.pb_pa[f] for f in fs], axis=0)
        order = np.argsort(-np.abs(dc))
        P(f"  {'Part-B cell (8 largest |delta|)':30s} {'cond':10s} {'N/fold':>6s} {'A pAUC2':>8s} {'B pAUC2':>8s} {'delta':>8s} | {'A@1%':>6s} {'B@1%':>6s}")
        for ci in order[:8]:
            c = run.pb_cells[ci]
            P(f"  {c:30s} {run.pb_cond[c]:10s} {'/'.join(str(len(run.pb_idx[f][c])) for f in fs):>6s} "
              f"{np.mean([ta.pb_pa[f][ci] for f in fs]):8.4f} {np.mean([tb.pb_pa[f][ci] for f in fs]):8.4f} {dc[ci]:+8.4f} | "
              f"{100*np.mean([ta.pb_tpr[f][ci] for f in fs]):5.1f}% {100*np.mean([tb.pb_tpr[f][ci] for f in fs]):5.1f}%")
        P(f"  cell-balanced PB pAUC2 delta without those 8 cells: {np.delete(dc, order[:8]).mean():+.4f} (with: {dc.mean():+.4f})")
        if has_w:
            dw = np.mean([ta.w_pa[f] - tb.w_pa[f] for f in fs], axis=0)
            dt = 100 * np.mean([ta.w_tpr[f] - tb.w_tpr[f] for f in fs], axis=0)
            P("  W55c delta per hold-out cell (pAUC2, TPR@1%): " + ", ".join(f"{run.w55_cells[ci]} {dw[ci]:+.3f} ({dt[ci]:+.1f})" for ci in np.argsort(-dw)))
    _emit(out, a.report, resolve)


def _emit(lines: list[str], report: str | None, resolve) -> None:
    text = "\n".join(lines) + "\n"
    if report:
        rp = Path(report)  # report paths are relative to the working directory, like any other output path
        if not rp.is_absolute():
            rp = Path.cwd() / rp
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(text)
        print(f"[written] {rp}  ({len(lines)} lines)")
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
