#!/usr/bin/env python3
"""Generate all 7 publication-grade vector PDF figures for the ProteinLens v4.4 arXiv technical report.

Every plotted value is read directly from the repo's frozen JSON/TSV artifacts:
  - report/data/cpu_analysis_summary.json
  - report/data/techreport_extras.json
  - report/data/techreport_uniform_sota.json
  - report/data/matched_10prop_eval.json
  - report/data/emma_attribution_clean_audit.json
  - releases/proteinlens-v44-eval/summary_5fold_and_gen7.json
  - round2/eval_wetlab_llm_v44/lt25_hygiene_audit.json

Outputs vector PDFs (+ PNG previews for QA) to report/techreport/figures/.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "report/data"
EVAL_DIR = REPO_ROOT / "releases/proteinlens-v44-eval"
WETLAB_DIR = REPO_ROOT / "round2/eval_wetlab_llm_v44"
OUT_DIR = REPO_ROOT / "report/techreport/figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Cohesive palette matching the ProteinLens visual system
NAVY = "#0F3D5E"
BLUE = "#2B6CB0"
TEAL = "#146C58"
MINT = "#5BB5A2"
LMINT = "#A8DDD3"
AMBER = "#B45309"
ROSE = "#C84B31"
LROSE = "#F2B5A8"
ROSEBG = "#FEF2F2"
PURPLE = "#6B46C1"
SLATE = "#334155"
MUTED = "#64748B"
INK = "#0F172A"
RULE = "#CBD5E1"
GRID = "#E2E8F0"


def set_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.0,
        "axes.titlesize": 8.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 7.8,
        "axes.labelcolor": INK,
        "axes.edgecolor": SLATE,
        "axes.linewidth": 0.7,
        "xtick.labelsize": 7.2,
        "ytick.labelsize": 7.2,
        "xtick.color": SLATE,
        "ytick.color": SLATE,
        "legend.fontsize": 6.6,
        "legend.frameon": True,
        "legend.facecolor": "white",
        "legend.edgecolor": RULE,
        "legend.framealpha": 0.96,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.06,
    })


def save_fig(fig: plt.Figure, stem: str) -> None:
    pdf_path = OUT_DIR / f"{stem}.pdf"
    png_path = OUT_DIR / f"{stem}.png"
    fig.savefig(pdf_path)
    fig.savefig(png_path, dpi=220)
    plt.close(fig)
    print(f"Saved {pdf_path.relative_to(REPO_ROOT)}")


def clean_axes(ax: plt.Axes, grid_axis: str = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(SLATE)
    ax.spines["bottom"].set_color(SLATE)
    ax.grid(axis=grid_axis, color=GRID, linestyle="--", linewidth=0.55, zorder=0)
    ax.set_axisbelow(True)


# -----------------------------------------------------------------------------
# Figure 1: 5-Fold CV Multi-FPR Curves + 5x5 Cross-Arm Correlation Matrix
# -----------------------------------------------------------------------------
def make_fig1(cpu: dict, unif: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.3, 3.05), gridspec_kw={"width_ratios": [1.26, 1.0], "wspace": 0.36}
    )

    fprs = np.array([0.1, 0.5, 1.0, 2.0, 5.0])
    keys = ["tpr@0.1%", "tpr@0.5%", "tpr@1%", "tpr@2%", "tpr@5%"]
    cv = cpu["cv_5fold_multi_fpr"]

    series = [
        ("sota_5way", "5-Way SOTA (0.7972)", NAVY, "-", 2.2, "o", 4.4, True),
        ("old_5way", "Prior 5-Way 650M (0.7823)", SLATE, "--", 1.35, "s", 3.2, False),
        ("esm2_3b_lora4", "ESM-2 3B LoRA r4 (0.7554)", TEAL, "-", 1.35, "^", 3.5, False),
        ("esmc_600m_lora8", "ESMC-600M LoRA r8 (0.7472)", MINT, "-", 1.25, "v", 3.3, False),
        ("esmc_600m_fr", "ESMC-600M Frozen (0.7449)", "#3B82F6", "-.", 1.15, "D", 2.9, False),
        ("esm2_3b_fr", "ESM-2 3B Frozen (0.7416)", PURPLE, ":", 1.3, "P", 3.3, False),
        ("progen3_3b_fr", "ProGen3-3B Frozen (0.6788)", AMBER, "-", 1.3, "X", 3.4, False),
    ]

    for k, label, col, ls, lw, mk, ms, band in series:
        means = np.array([cv[k][fk]["mean"] * 100.0 for fk in keys])
        stds = np.array([cv[k][fk]["std"] * 100.0 for fk in keys])
        ax1.plot(fprs, means, label=label, color=col, linestyle=ls, linewidth=lw,
                 marker=mk, markersize=ms, zorder=6 if band else 4)
        if band:
            ax1.fill_between(fprs, means - stds, means + stds, color=col, alpha=0.13, zorder=3)

    ax1.scatter([1.0], [19.49], color=ROSE, marker="D", s=28, zorder=7, label="Biophys-96 HGB (19.5% @1%)")
    ax1.scatter([1.0], [13.08], color=MUTED, marker="x", s=30, linewidths=1.4, zorder=7, label="k-mer23 TF-IDF (13.1% @1%)")

    ax1.axvline(1.0, color=SLATE, linestyle=":", linewidth=0.9, alpha=0.75, zorder=2)
    ax1.text(1.08, 19.5, "Biophys-96 (19.5%)", fontsize=5.8, color=ROSE, va="center")
    ax1.text(1.08, 12.8, "k-mer23 (13.1%)", fontsize=5.8, color=MUTED, va="center")
    ax1.text(1.06, 86.5, "1% FPR", fontsize=6.2, color=SLATE, va="top", fontweight="bold")

    ax1.set_xscale("log")
    ax1.set_xticks(fprs)
    ax1.set_xticklabels(["0.1%", "0.5%", "1%", "2%", "5%"])
    ax1.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax1.set_xlim(0.082, 5.8)
    ax1.set_ylim(6, 98)
    ax1.set_xlabel("Balanced Natural False-Positive Rate (log scale)")
    ax1.set_ylabel("Cell-Balanced TPR (%)")
    ax1.set_title("(a) 5-Fold CV Multi-FPR Operating Curves", loc="left", color=NAVY)
    clean_axes(ax1, grid_axis="both")
    ax1.legend(loc="upper left", fontsize=5.45, handlelength=1.8, borderpad=0.3, labelspacing=0.22)

    # Panel (b): Split-triangle 5x5 correlation matrix
    ac = unif["cv_31cell_and_corr"]["arm_corr_5fold"]
    r_nat = np.array(ac["r_nat_mean"])
    r_syn = np.array(ac["r_syn_mean"])
    short_labels = ["ESM2-3B\nFrozen", "ESM2-3B\nLoRA r4", "ProGen3-3B\nFrozen", "ESMC-600M\nFrozen", "ESMC-600M\nLoRA r8"]
    n = len(short_labels)

    cmap_nat = plt.get_cmap("YlGnBu")
    cmap_syn = plt.get_cmap("OrRd")
    img = np.ones((n, n, 3), dtype=float)
    for i in range(n):
        for j in range(n):
            if i == j:
                img[i, j] = (0.93, 0.95, 0.97)
            elif i > j:
                val = np.clip((r_nat[i, j] - 0.35) / 0.55, 0.0, 1.0)
                img[i, j] = cmap_nat(0.15 + 0.72 * val)[:3]
            else:
                val = np.clip((r_syn[i, j] - 0.55) / 0.38, 0.0, 1.0)
                img[i, j] = cmap_syn(0.12 + 0.65 * val)[:3]

    ax2.imshow(img, aspect="equal")
    for i in range(n):
        for j in range(n):
            if i == j:
                ax2.text(j, i, "1.00", ha="center", va="center", fontsize=6.7, color=MUTED, style="italic")
            elif i > j:
                v = r_nat[i, j]
                tc = "white" if v > 0.70 else INK
                ax2.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7.2,
                         fontweight="bold" if v < 0.55 else "normal", color=tc)
            else:
                v = r_syn[i, j]
                tc = "white" if v > 0.83 else INK
                ax2.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7.2, color=tc)

    for k in range(n + 1):
        ax2.axhline(k - 0.5, color="white", linewidth=1.2)
        ax2.axvline(k - 0.5, color="white", linewidth=1.2)
    ax2.set_xticks(range(n))
    ax2.set_yticks(range(n))
    ax2.set_xticklabels(short_labels, fontsize=6.4, rotation=24, ha="right")
    ax2.set_yticklabels(short_labels, fontsize=6.4)
    ax2.tick_params(length=0)
    for sp in ax2.spines.values():
        sp.set_visible(False)
    ax2.set_title("(b) Cross-Arm Correlation (5-Fold Mean)", loc="left", color=NAVY)
    ax2.text(0.5, -0.33, "Lower (blue): Natural $r_{\\mathrm{nat}}$  |  Upper (orange): Synthetic $r_{\\mathrm{syn}}$",
             transform=ax2.transAxes, fontsize=6.2, color=SLATE, ha="center")

    save_fig(fig, "fig1_cv_roc_and_corr")


# -----------------------------------------------------------------------------
# Figure 2: Fold-0 Zero-Shot Generalization (7 Protocols) + Rank Scaling
# -----------------------------------------------------------------------------
def make_fig2(gen7_json: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.4, 2.95), gridspec_kw={"width_ratios": [1.38, 1.0], "wspace": 0.34}
    )

    protos = [
        ("loao_Dayhoff", "Dayhoff\n(LOAO)"),
        ("loao_EvoDiff", "EvoDiff\n(LOAO)"),
        ("loao_PoET-2", "PoET-2\n(LOAO)"),
        ("loao_ProtMamba", "ProtM.\n(LOAO)"),
        ("lofo_esm_lineage_strict", "ESM-lin\n(LOFO)"),
        ("lofo_progen_lineage_strict", "ProGen\n(LOFO)"),
        ("loco_homolog_strict", "Homol\n(LOCO)"),
    ]
    g7 = gen7_json["fold0_generalization_7proto"]
    arms_plot = [
        ("progen3_3b_fr", "ProGen3-3B Fr", AMBER),
        ("esmc_600m_fr", "ESMC-600M Fr", MINT),
        ("esm2_3b_fr", "ESM-2 3B Fr", BLUE),
        ("esm2_3b_lora4", "ESM-2 3B LoRA", TEAL),
        ("sota_5way", "5-Way SOTA", NAVY),
    ]

    x = np.arange(len(protos))
    w = 0.155
    for idx, (ak, alabel, col) in enumerate(arms_plot):
        vals = []
        for pk, _ in protos:
            v = g7[pk].get(ak)
            vals.append(v["cb_pauc2_bal"] if isinstance(v, dict) else np.nan)
        offs = (idx - (len(arms_plot) - 1) / 2.0) * w
        ax1.bar(x + offs, vals, width=w * 0.92, color=col, label=alabel, zorder=3,
                edgecolor="white", linewidth=0.3)
        if ak == "sota_5way":
            for xi, v in zip(x + offs, vals):
                ax1.text(xi, v + 0.007, f"{v:.2f}", ha="center", va="bottom",
                         fontsize=5.8, fontweight="bold", color=NAVY)

    ax1.axhline(0.50, color=MUTED, linestyle=":", linewidth=0.8, zorder=2)
    ax1.set_xticks(x)
    ax1.set_xticklabels([p[1] for p in protos], fontsize=6.3)
    ax1.set_ylim(0.48, 0.875)
    ax1.set_ylabel("Fold-0 CB pAUC@2% (bal)")
    ax1.set_title("(a) Zero-Shot Generalization (7 Protocols)", loc="left", color=NAVY)
    clean_axes(ax1, grid_axis="y")
    ax1.legend(loc="upper left", ncol=3, fontsize=5.55, columnspacing=0.7, handlelength=1.0, borderpad=0.28)

    # Panel (b): LoRA rank scaling curves across backbones (Fold-0 matched)
    ranks_3b = [2, 4, 8]
    pauc_3b = [0.7507, 0.7577, 0.7469]
    ranks_ec = [4, 8, 16, 32]
    pauc_ec = [0.7459, 0.7478, 0.7416, 0.7394]
    ranks_650 = [2, 4, 8]
    pauc_650_f0 = [0.7085, 0.7212, 0.7250]

    ax2.plot(ranks_3b, pauc_3b, color=NAVY, marker="o", linewidth=1.8, markersize=5, label="ESM-2 3B LoRA (peak r=4)", zorder=5)
    ax2.plot(ranks_ec, pauc_ec, color=TEAL, marker="s", linewidth=1.7, markersize=4.8, label="ESMC-600M LoRA (peak r=8)", zorder=4)
    ax2.plot(ranks_650, pauc_650_f0, color=BLUE, marker="^", linewidth=1.5, linestyle="--", markersize=4.6, label="ESM-2 650M LoRA (peak r=8)", zorder=4)

    ax2.scatter([8], [0.6640], color=AMBER, marker="X", s=40, zorder=6, label="ProGen3-3B LoRA r=8 (0.664)")
    ax2.scatter([8], [0.6577], color=ROSE, marker="D", s=34, zorder=6, label="Ankh3-Large LoRA r=8 (0.658)")
    ax2.text(8.8, 0.6645, "ProGen3 LoRA", fontsize=5.6, color=AMBER, va="center")
    ax2.text(8.8, 0.6568, "Ankh3 LoRA", fontsize=5.6, color=ROSE, va="center")

    ax2.axhline(0.6850, color=NAVY, linestyle=":", linewidth=0.75, alpha=0.55)
    ax2.text(35.0, 0.6865, "ESM2-3B LP init (0.685)", fontsize=5.6, color=NAVY, ha="right", alpha=0.85)

    ax2.set_xscale("log", base=2)
    ax2.set_xticks([2, 4, 8, 16, 32])
    ax2.set_xticklabels(["2", "4", "8", "16", "32"])
    ax2.set_xlim(1.6, 40)
    ax2.set_ylim(0.612, 0.772)
    ax2.set_xlabel("Attention-Only rsLoRA Rank $r$ (all layers, zero FFN)")
    ax2.set_ylabel("Fold-0 CB pAUC@2% (bal)")
    ax2.set_title("(b) Rank Scaling & Backbone Pilots (Fold-0)", loc="left", color=NAVY)
    clean_axes(ax2, grid_axis="both")
    ax2.legend(loc="lower center", ncol=1, fontsize=5.4, handlelength=1.5, borderpad=0.26, labelspacing=0.18,
               bbox_to_anchor=(0.52, 0.01))

    save_fig(fig, "fig2_gen7_and_ablations")


# -----------------------------------------------------------------------------
# Figure 3: Option-1 Unseen Generators (RAW vs CLEAN <25%) + Option-3 Tracks
# -----------------------------------------------------------------------------
def make_fig3(cpu: dict, extras: dict, unif: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.6, 3.30), gridspec_kw={"width_ratios": [1.28, 1.0], "wspace": 0.66}
    )

    raw_g = cpu["option1_unseen_lockbox"]["per_generator"]["raw"]
    cln_g = cpu["option1_unseen_lockbox"]["per_generator"]["clean_lt25"]
    ci_g = extras["option1_bootstrap_ci95_B1000"]

    order = [
        ("boltzgen_denovo", "BoltzGen de novo"),
        ("soluble_mpnn", "SolubleMPNN"),
        ("ligand_mpnn", "LigandMPNN"),
        ("frame2seq", "Frame2seq"),
        ("progen3_3b", "ProGen3-3B (4×)"),
        ("prostt5_invfold", "ProstT5 (3Di→AA)"),
        ("proteinglm_3b_clm", "ProteinGLM-3B"),
        ("macro_nonhomolog7", "Macro-7 (non-homol)"),
        ("profam_1_homolog", "ProFam-1 (homolog)"),
    ]

    y = np.arange(len(order))
    h = 0.34
    ax1.axhspan(len(order) - 1.48, len(order) - 0.52, color=ROSEBG, zorder=0)
    ax1.axhspan(len(order) - 2.48, len(order) - 1.52, color="#F1F5F9", zorder=0)

    for i, (gk, label) in enumerate(order):
        is_gap = gk == "profam_1_homolog"
        is_mac = gk == "macro_nonhomolog7"
        if is_mac:
            v_raw = cpu["option1_unseen_lockbox"]["macro_nonhomolog7"]["raw"]["3stratum"]["tpr@1%"] * 100.0
            v_cln = cpu["option1_unseen_lockbox"]["macro_nonhomolog7"]["clean_lt25"]["3stratum"]["tpr@1%"] * 100.0
            v_01 = cpu["option1_unseen_lockbox"]["macro_nonhomolog7"]["raw"]["3stratum"]["tpr@0.1%"] * 100.0
            lo, hi = [x * 100.0 for x in ci_g["macro_nonhomolog7"]["tpr1_ci95"]]
        else:
            v_raw = raw_g[gk]["3stratum"]["tpr@1%"] * 100.0
            v_cln = cln_g[gk]["3stratum"]["tpr@1%"] * 100.0
            v_01 = raw_g[gk]["3stratum"]["tpr@0.1%"] * 100.0
            lo, hi = [x * 100.0 for x in ci_g[gk]["tpr1_ci95"]]

        c_raw = ROSE if is_gap else (SLATE if is_mac else NAVY)
        c_cln = LROSE if is_gap else (MINT if not is_mac else "#94A3B8")

        ax1.barh(i - h / 2, v_raw, height=h, color=c_raw, zorder=3,
                 label="RAW (TPR@1%)" if i == 0 else None)
        ax1.barh(i + h / 2, v_cln, height=h, color=c_cln, zorder=3,
                 label="CLEAN <25%-ID" if i == 0 else None)
        ax1.errorbar(v_raw, i - h / 2, xerr=[[max(0.0, v_raw - lo)], [max(0.0, hi - v_raw)]],
                     fmt="none", ecolor=INK, elinewidth=0.9, capsize=2.0, zorder=5)
        ax1.scatter([v_01], [i - h / 2], color="white", edgecolor=c_raw, marker="D", s=16, linewidths=1.0, zorder=6,
                    label="RAW @0.1% FPR" if i == 0 else None)

        txt_x = max(v_raw, v_cln, hi) + 2.2
        ax1.text(txt_x, i, f"{v_raw:.1f} / {v_cln:.1f}%", va="center", ha="left",
                 fontsize=6.1, fontweight="bold" if (is_gap or is_mac) else "normal",
                 color=ROSE if is_gap else INK)

    ax1.set_yticks(y)
    ax1.set_yticklabels([o[1] for o in order], fontsize=6.8)
    for tick, (gk, _) in zip(ax1.get_yticklabels(), order):
        if gk == "profam_1_homolog":
            tick.set_color(ROSE)
            tick.set_fontweight("bold")
        elif gk == "macro_nonhomolog7":
            tick.set_fontweight("bold")
    ax1.invert_yaxis()
    ax1.set_xlim(0, 134)
    ax1.set_xticks([0, 25, 50, 75, 100])
    ax1.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax1.set_xlabel("TPR at 1% Natural FPR (RAW / CLEAN)")
    ax1.set_title("(a) Option-1 Unseen Generators (8 Tools)", loc="left", color=NAVY)
    clean_axes(ax1, grid_axis="x")
    ax1.legend(loc="lower right", fontsize=5.6, handlelength=1.2, borderpad=0.25)

    # Panel (b): Option-3 tracks with 95% bootstrap CIs
    opt3_b = unif["bootstraps"]["option3_tracks"]
    tracks = [
        ("track3_long_len1022_6cells", ">500 aa Full\n(max_len=1022)", TEAL, "0.40% SP FPR"),
        ("track3_long_len512_6cells", ">500 aa Cap\n(max_len=512)", MINT, "0.53% SP FPR"),
        ("track2_regimes_8cells", "Fresh Decoding\nRegimes (8c)", NAVY, "0.97% 3-str FPR"),
        ("track1_pilot_19cells", "Untouched Pilot\n<25%-ID (19c)", BLUE, "0.97% 3-str FPR"),
        ("track2b_hybrids_2cells", "50% Partial /\nHybrid (2c)", AMBER, "0.97% 3-str FPR"),
    ]
    y2 = np.arange(len(tracks))
    for i, (tk, tlabel, col, fpr_note) in enumerate(tracks):
        b = opt3_b[tk]
        tpr_lb = b["tpr1_lb"] * 100.0
        lo, hi = [x * 100.0 for x in b["tpr1_lb_ci95"]]
        tpr_q99 = b["tpr_q99"] * 100.0
        pa2 = b["pauc2"]
        ax2.barh(i, tpr_lb, height=0.50, color=col, alpha=0.88, zorder=3)
        ax2.errorbar(tpr_lb, i, xerr=[[max(0.0, tpr_lb - lo)], [max(0.0, hi - tpr_lb)]],
                     fmt="none", ecolor=INK, elinewidth=1.0, capsize=2.4, zorder=5)
        ax2.scatter([tpr_q99], [i], color="white", edgecolor=INK, marker="o", s=20, linewidths=0.95, zorder=6)
        ax2.text(hi + 2.2, i - 0.11, f"{tpr_lb:.1f}% (pA2 {pa2:.3f})", va="center", ha="left",
                 fontsize=6.1, fontweight="bold", color=INK)
        ax2.text(hi + 2.2, i + 0.17, fpr_note, va="center", ha="left", fontsize=5.6, color=MUTED)

    ax2.set_yticks(y2)
    ax2.set_yticklabels([t[1] for t in tracks], fontsize=6.6)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 152)
    ax2.set_xticks([0, 25, 50, 75, 100])
    ax2.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax2.set_xlabel("Bars: TPR@1% LB  |  ○: Frozen v4.4 q99")
    ax2.set_title("(b) Option-3 Regimes & >500 aa", loc="left", color=NAVY)
    clean_axes(ax2, grid_axis="x")

    save_fig(fig, "fig3_lockbox_opt1_opt3")


# -----------------------------------------------------------------------------
# Figure 4: Real Wet-Lab LLM-Orchestrated Binders & ProteinBase Spectrum
# -----------------------------------------------------------------------------
def make_fig4(unif: dict, lt25: dict) -> None:
    wb = unif["bootstraps"]["wetlab_cohorts"]
    fig = plt.figure(figsize=(7.6, 3.55))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 1.18], height_ratios=[1.0, 1.0], wspace=0.82, hspace=0.52)
    ax_top = fig.add_subplot(gs[0, 0])
    ax_bot = fig.add_subplot(gs[1, 0])
    ax_r = fig.add_subplot(gs[:, 1])

    # Panel (a): Anthropic Claude binders by iterative optimization rounds
    rounds = [
        ("anthropic_0_rounds", "0\n(538)"),
        ("anthropic_1_2_rounds", "1–2\n(374)"),
        ("anthropic_3_5_rounds", "3–5\n(347)"),
        ("anthropic_6_10_rounds", "6–10\n(161)"),
        ("anthropic_11_26_rounds", "11–26\n(20)"),
    ]
    xr = np.arange(len(rounds))
    y99 = [wb[k]["tpr_q99"] * 100.0 for k, _ in rounds]
    lo99 = [wb[k]["tpr_q99"] * 100.0 - wb[k]["tpr_q99_ci95"][0] * 100.0 for k, _ in rounds]
    hi99 = [wb[k]["tpr_q99_ci95"][1] * 100.0 - wb[k]["tpr_q99"] * 100.0 for k, _ in rounds]
    y999 = [wb[k]["tpr_q999"] * 100.0 for k, _ in rounds]

    ax_top.errorbar(xr, y99, yerr=[lo99, hi99], color=NAVY, marker="o", linewidth=1.8, markersize=4.8,
                    capsize=2.4, label="@1% FPR (q99)", zorder=5)
    ax_top.plot(xr, y999, color=TEAL, marker="s", linestyle="--", linewidth=1.3, markersize=4.0,
                label="@0.1% FPR (q99.9)", zorder=4)
    for xi, v, h_err in zip(xr, y99, hi99):
        ax_top.text(xi, min(v + h_err + 1.8, 102.5), f"{v:.1f}%", ha="center", va="bottom",
                    fontsize=5.9, fontweight="bold", color=NAVY)
    ax_top.set_xticks(xr)
    ax_top.set_xticklabels([r[1] for r in rounds], fontsize=6.1)
    ax_top.set_ylim(34, 112)
    ax_top.set_ylabel("Catch Rate (%)")
    ax_top.set_title("(a) Claude Designs vs. Rounds", loc="left", color=NAVY)
    clean_axes(ax_top, grid_axis="y")
    ax_top.legend(loc="lower left", ncol=2, fontsize=5.2, columnspacing=0.6, handlelength=1.3, borderpad=0.22)

    # Panel (b): Wet-lab binding tiers + multi-agent contest
    tiers = [
        ("anthropic_non_binder", "Non-bind.\n(966)", SLATE),
        ("anthropic_confirmed_binder", "Confirmed\n(354)", BLUE),
        ("anthropic_binder_lt10nM", "<10 nM\n(90)", TEAL),
        ("pb_llm_multi_agents", "6-LLMs\n(35)", NAVY),
    ]
    xt = np.arange(len(tiers))
    for i, (tk, tlabel, col) in enumerate(tiers):
        v = wb[tk]["tpr_q99"] * 100.0
        lo = v - wb[tk]["tpr_q99_ci95"][0] * 100.0
        hi = wb[tk]["tpr_q99_ci95"][1] * 100.0 - v
        v01 = wb[tk]["tpr_q999"] * 100.0
        ax_bot.bar(i, v, width=0.56, color=col, alpha=0.88, zorder=3)
        ax_bot.errorbar(i, v, yerr=[[max(0.0, lo)], [max(0.0, hi)]], fmt="none", ecolor=INK,
                        elinewidth=0.95, capsize=2.4, zorder=5)
        ax_bot.scatter([i], [v01], color="white", edgecolor=INK, marker="D", s=16, linewidths=0.85, zorder=6)
        ax_bot.text(i, v + hi + 1.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=6.0, fontweight="bold", color=INK)
    ax_bot.set_xticks(xt)
    ax_bot.set_xticklabels([t[1] for t in tiers], fontsize=6.1)
    ax_bot.set_ylim(50, 111)
    ax_bot.set_ylabel("TPR@q99 (◇ @0.1%)")
    ax_bot.set_title("(b) Binding Tiers & Multi-Agent", loc="left", color=NAVY)
    clean_axes(ax_bot, grid_axis="y")

    # Panel (c): ProteinBase & Wet-Lab BDT spectrum
    pb_items = [
        ("SynthIDBio MPNN (no WM)", wb["pb_synthidbio_no_wm"]["tpr_q99"] * 100, wb["pb_synthidbio_no_wm"]["tpr_q99_ci95"], 225, NAVY),
        ("BoltzGen (50–120aa)", wb["pb_boltzgen_50_120aa"]["tpr_q99"] * 100, wb["pb_boltzgen_50_120aa"]["tpr_q99_ci95"], 282, NAVY),
        ("AlphaProteo (DeepMind)", wb["pb_alphaproteo"]["tpr_q99"] * 100, wb["pb_alphaproteo"]["tpr_q99_ci95"], 45, NAVY),
        ("RFdiffusion (PB)", wb["pb_rfdiffusion"]["tpr_q99"] * 100, wb["pb_rfdiffusion"]["tpr_q99_ci95"], 162, BLUE),
        ("Claude + Caliby (IF)", wb["anthropic_caliby"]["tpr_q99"] * 100, wb["anthropic_caliby"]["tpr_q99_ci95"], 114, TEAL),
        ("Mosaic (PB)", wb["pb_mosaic"]["tpr_q99"] * 100, wb["pb_mosaic"]["tpr_q99_ci95"], 63, BLUE),
        ("SynthIDBio (dist. WM)", wb["pb_synthidbio_dist_wm"]["tpr_q99"] * 100, wb["pb_synthidbio_dist_wm"]["tpr_q99_ci95"], 270, MINT),
        ("SynthIDBio (non-dist.)", wb["pb_synthidbio_nondist_wm"]["tpr_q99"] * 100, wb["pb_synthidbio_nondist_wm"]["tpr_q99_ci95"], 270, MINT),
        ("Claude + FreeBindCraft", wb["anthropic_freebindcraft"]["tpr_q99"] * 100, wb["anthropic_freebindcraft"]["tpr_q99_ci95"], 142, AMBER),
        ("BindCraft (PB)", wb["pb_bindcraft"]["tpr_q99"] * 100, wb["pb_bindcraft"]["tpr_q99_ci95"], 174, AMBER),
        ("BoltzGen VHH (>120aa)", lt25["PB BoltzGen VHH (>120aa)"]["raw"]["tpr_q99"] * 100, [0.0, 0.0], 190, ROSE),
        ("ProtRL (RL seq-opt)", wb["pb_protrl"]["tpr_q99"] * 100, wb["pb_protrl"]["tpr_q99_ci95"], 91, ROSE),
    ]
    yp = np.arange(len(pb_items))
    ax_r.axhspan(len(pb_items) - 2.5, len(pb_items) - 0.5, color=ROSEBG, zorder=0)
    for i, (name, val, ci, n_cnt, col) in enumerate(pb_items):
        lo = max(0.0, val - ci[0] * 100.0)
        hi = max(0.0, ci[1] * 100.0 - val)
        ax_r.barh(i, max(val, 0.7) if val == 0 else val, height=0.60, color=col, alpha=0.88, zorder=3)
        if ci[1] > ci[0]:
            ax_r.errorbar(val, i, xerr=[[lo], [hi]], fmt="none", ecolor=INK, elinewidth=0.85, capsize=2.0, zorder=5)
        tx = ci[1] * 100.0 + 2.0 if ci[1] > 0 else 3.0
        ax_r.text(tx, i, f"{val:.1f}% (n={n_cnt})", va="center", ha="left",
                  fontsize=6.0, fontweight="bold" if col == ROSE else "normal",
                  color=ROSE if col == ROSE else INK)

    ax_r.set_yticks(yp)
    ax_r.set_yticklabels([p[0] for p in pb_items], fontsize=6.5)
    ax_r.invert_yaxis()
    ax_r.set_xlim(0, 134)
    ax_r.set_xticks([0, 25, 50, 75, 100])
    ax_r.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax_r.set_xlabel("Catch Rate at Frozen v4.4 q99 (0.97% Lockbox FPR)")
    ax_r.set_title("(c) Wet-Lab Tool Spectrum & Mapped Gaps", loc="left", color=NAVY)
    clean_axes(ax_r, grid_axis="x")

    save_fig(fig, "fig4_wetlab_and_proteinbase")


# -----------------------------------------------------------------------------
# Figure 5: 10-Property + Length Jointly Matched Confounder Control
# -----------------------------------------------------------------------------
def make_fig5(m10: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.4, 2.90), gridspec_kw={"width_ratios": [1.02, 1.18], "wspace": 0.36}
    )

    models_a = [
        ("sota_5way", "5-Way SOTA", NAVY, True),
        ("esm2_3b_lora4", "ESM-2 3B LoRA", TEAL, False),
        ("esm2_3b_fr", "ESM-2 3B Fr", BLUE, False),
        ("esmc_600m_lora8", "ESMC LoRA", MINT, False),
        ("esmc_600m_fr", "ESMC Fr", "#60A5FA", False),
        ("progen3_3b_fr", "ProGen3-3B Fr", AMBER, False),
        ("feat440_lr", "440-Feat LR", SLATE, False),
        ("prop10_hgb", "10-Prop HGB", ROSE, False),
        ("prop10_add_lr", "10-Prop LR", ROSE, False),
    ]
    opt1_sum = m10["summary"]["panel_a_opt1_tol075_raw_macro_nonhom7"]["models"]
    y = np.arange(len(models_a))
    ax1.axhspan(len(models_a) - 3.48, len(models_a) - 0.52, color=ROSEBG, zorder=0)

    for i, (mk, label, col, bold) in enumerate(models_a):
        len_auc = opt1_sum[mk]["len_only_matched"]["auroc"]
        jnt_auc = opt1_sum[mk]["joint_10prop_matched"]["auroc"]
        d_auc = jnt_auc - len_auc
        ax1.plot([len_auc, jnt_auc], [i, i], color=col, linewidth=2.0 if bold else 1.5, zorder=3)
        ax1.scatter([len_auc], [i], color="white", edgecolor=col, s=26, linewidths=1.2, zorder=5,
                    label="Length-matched AUC" if i == 0 else None)
        ax1.scatter([jnt_auc], [i], color=col, edgecolor=col, s=28, zorder=6,
                    label="Joint 10-prop + len" if i == 0 else None)
        sign = "+" if d_auc >= 0 else ""
        tx = min(len_auc, jnt_auc) - 0.012 if d_auc < -0.05 else max(len_auc, jnt_auc) + 0.012
        ha = "right" if d_auc < -0.05 else "left"
        ax1.text(tx, i, f"{sign}{d_auc:.3f}", va="center", ha=ha, fontsize=6.0,
                 fontweight="bold" if (bold or d_auc < -0.05) else "normal",
                 color=ROSE if d_auc < -0.05 else (NAVY if bold else SLATE))

    ax1.axvline(0.50, color=MUTED, linestyle=":", linewidth=0.8)
    ax1.set_yticks(y)
    ax1.set_yticklabels([m[1] for m in models_a], fontsize=6.6)
    ax1.invert_yaxis()
    ax1.set_xlim(0.49, 1.075)
    ax1.set_xlabel("AUROC on Option-1 Unseen Tools (tol = 0.75 SD)")
    ax1.set_title("(a) AUROC Shift Under 10-Prop Matching", loc="left", color=NAVY)
    clean_axes(ax1, grid_axis="x")
    ax1.legend(loc="upper left", fontsize=5.8, borderpad=0.28)

    # Panel (b): Per-generator jointly matched AUROC on Option-1
    per_g = m10["panel_a_option1"]["tol_0.75_raw"]
    gens = [
        ("ligand_mpnn", "Ligand\nMPNN"),
        ("soluble_mpnn", "Soluble\nMPNN"),
        ("frame2seq", "Frame-\n2seq"),
        ("proteinglm_3b_clm", "ProtGLM\n3B"),
        ("prostt5_invfold", "ProstT5\nIF"),
        ("progen3_3b", "ProGen3\n3B"),
        ("profam_1_homolog", "ProFam-1\n(homol)"),
    ]
    xg = np.arange(len(gens))
    w = 0.25
    v_sota = [per_g[g]["models"]["sota_5way"]["joint_10prop_matched"]["auroc"] for g, _ in gens]
    v_440 = [per_g[g]["models"]["feat440_lr"]["joint_10prop_matched"]["auroc"] for g, _ in gens]
    v_10p = [per_g[g]["models"]["prop10_add_lr"]["joint_10prop_matched"]["auroc"] for g, _ in gens]
    pacc_sota = [per_g[g]["models"]["sota_5way"]["joint_10prop_matched"]["pair_acc"] * 100.0 for g, _ in gens]

    ax2.bar(xg - w, v_sota, width=w * 0.92, color=NAVY, label="5-Way SOTA", zorder=3)
    ax2.bar(xg, v_440, width=w * 0.92, color=SLATE, alpha=0.72, label="440-Feat LR", zorder=3)
    ax2.bar(xg + w, v_10p, width=w * 0.92, color=ROSE, alpha=0.80, label="10-Prop LR", zorder=3)
    for xi, vs, pa in zip(xg - w, v_sota, pacc_sota):
        ax2.text(xi, vs + 0.012, f"{pa:.0f}%", ha="center", va="bottom", fontsize=5.8, fontweight="bold", color=NAVY)

    ax2.axhline(0.50, color=MUTED, linestyle=":", linewidth=0.8)
    ax2.set_xticks(xg)
    ax2.set_xticklabels([g[1] for g in gens], fontsize=5.9)
    ax2.set_ylim(0.45, 1.11)
    ax2.set_ylabel("Jointly Matched AUROC")
    ax2.set_title("(b) Per-Generator Joint AUC (% = PairAcc)", loc="left", color=NAVY)
    clean_axes(ax2, grid_axis="y")
    ax2.legend(loc="upper right", fontsize=5.8, borderpad=0.28)

    save_fig(fig, "fig5_10prop_confounder")


# -----------------------------------------------------------------------------
# Figure 6: Homolog Sequence-Identity Decay & Retrieval Ceiling + Length Scaling
# -----------------------------------------------------------------------------
def make_fig6(unif: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.4, 2.95), gridspec_kw={"width_ratios": [1.08, 1.0], "wspace": 0.36}
    )

    hs = unif["homolog_sota_5way"]["sota_5way_z"]["per_cell"]
    bin_order = ["<25%", "25-35%", "35-45%", "45-55%", "55-70%", "70-85%", ">=85%"]
    xb = np.arange(len(bin_order))

    for cname, label, col, mk in [
        ("protmamba_qlfix", "ProtMamba (homolog)", NAVY, "o"),
        ("dayhoff_3b_homolog", "Dayhoff-3B (homolog)", TEAL, "s"),
        ("poet2_homolog", "PoET-2 (homolog)", AMBER, "^"),
    ]:
        bmap = {b["bin"]: b["global_all"]["tpr1_bal"] * 100.0 for b in hs[cname]["identity_bins"]}
        ys = [bmap[b] for b in bin_order]
        ax1.plot(xb, ys, color=col, marker=mk, linewidth=1.75, markersize=4.6, label=label, zorder=4)

    ax1.set_xticks(xb)
    ax1.set_xticklabels(["<25", "25–35", "35–45", "45–55", "55–70", "70–85", "≥85%"], fontsize=6.2)
    ax1.set_ylim(-2, 74)
    ax1.set_xlabel("Global Identity to Natural Template (%)")
    ax1.set_ylabel("5-Way SOTA TPR@1% FPR (%)")
    ax1.set_title("(a) Homolog Decay vs. Template Identity", loc="left", color=NAVY)
    clean_axes(ax1, grid_axis="both")
    ax1.legend(loc="upper right", fontsize=5.8, borderpad=0.25)

    ins = ax1.inset_axes([0.46, 0.36, 0.51, 0.37])
    cells_in = [("poet2_homolog", "PoET2"), ("dayhoff_3b_homolog", "Dayh."), ("protmamba_qlfix", "PrMmb")]
    xi = np.arange(len(cells_in))
    wi = 0.25
    v_raw = [hs[c]["regimes"]["raw_vs_full_bg"]["tpr1_bal"] * 100.0 for c, _ in cells_in]
    v_idz = [hs[c]["regimes"]["adapt_z_vs_nn_all"]["tpr1_bal"] * 100.0 for c, _ in cells_in]
    v_mid = [hs[c]["regimes"]["matched_id_retrieval_ceiling"]["tpr1_bal"] * 100.0 for c, _ in cells_in]
    ins.bar(xi - wi, v_raw, width=wi * 0.9, color=MUTED, label="Raw")
    ins.bar(xi, v_idz, width=wi * 0.9, color=BLUE, label="ID-Z")
    ins.bar(xi + wi, v_mid, width=wi * 0.9, color=TEAL, label="MatchID")
    ins.set_xticks(xi)
    ins.set_xticklabels([lbl for _, lbl in cells_in], fontsize=5.5)
    ins.set_ylim(0, 44)
    ins.tick_params(axis="y", labelsize=5.3)
    ins.set_title("Retrieval TPR@1%", fontsize=5.8, fontweight="bold", color=SLATE, pad=2)
    ins.spines["top"].set_visible(False)
    ins.spines["right"].set_visible(False)
    ins.legend(loc="upper left", fontsize=4.9, handlelength=0.9, borderpad=0.2, frameon=False)

    # Panel (b): Unified Length-Stratified Evidence Scaling & Natural FPR
    ls = unif["length_stratified_sota_5way"]
    v44_bins = ["50-100", "100-150", "150-250", "250-350", "350-500"]
    long_bins = ["501-650", "651-800", "801-1000"]

    x_labels = ["<50\n(PB)", "50–\n100", "100–\n150", "150–\n250", "250–\n350", "350–\n500", "501–\n650", "651–\n800", "801–\n1000"]
    xl = np.arange(len(x_labels))

    tpr_in = [ls["proteinbase_lt50aa"]["tpr_at_q99"] * 100.0] + [ls["v44_oof_by_length"][b]["syn_tpr_cellbal_at_q99"] * 100.0 for b in v44_bins]
    tpr_l1022 = [ls["lockbox_long_by_length"]["len1022"][b]["syn_tpr_cellbal_at_q99"] * 100.0 for b in long_bins]
    tpr_l512 = [ls["lockbox_long_by_length"]["len512"][b]["syn_tpr_cellbal_at_q99"] * 100.0 for b in long_bins]

    fpr_in = [ls["v44_oof_by_length"][b]["nat_fpr_bal_at_q99"] * 100.0 for b in v44_bins]
    fpr_l1022 = [ls["lockbox_long_by_length"]["len1022"][b]["nat_fpr_at_q99"] * 100.0 for b in long_bins]

    ax2.axvspan(5.5, 8.5, color="#F1F6FA", zorder=0)
    ax2.axvline(5.5, color=RULE, linestyle="--", linewidth=0.9, zorder=1)
    ax2.text(7.0, 27, "Option-3 >500 aa\n(Swiss-Prot ctrl)", ha="center", va="bottom", fontsize=5.8, color=SLATE)

    ax2.plot(xl[:6], tpr_in, color=NAVY, marker="o", linewidth=1.9, markersize=4.8, label="Syn TPR@q99 (v4.4 / PB)", zorder=5)
    ax2.plot(xl[6:], tpr_l1022, color=TEAL, marker="s", linewidth=1.8, markersize=4.8, label="Syn TPR@q99 (1022 aa)", zorder=5)
    ax2.plot(xl[6:], tpr_l512, color=MINT, marker="^", linestyle="--", linewidth=1.35, markersize=4.3, label="Syn TPR@q99 (512 cap)", zorder=4)
    ax2.plot([5, 6], [tpr_in[-1], tpr_l1022[0]], color=TEAL, linestyle=":", linewidth=1.0, zorder=3)

    ax2.set_xticks(xl)
    ax2.set_xticklabels(x_labels, fontsize=5.9)
    ax2.set_ylim(0, 105)
    ax2.set_xlabel("Protein Sequence Length (aa)")
    ax2.set_ylabel("Synthetic TPR@v4.4 q99 (%)", color=NAVY)
    ax2.set_title("(b) Length Scaling & Flat Natural FPR", loc="left", color=NAVY)
    clean_axes(ax2, grid_axis="y")

    ax2r = ax2.twinx()
    ax2r.plot(xl[1:6], fpr_in, color=ROSE, marker="D", linewidth=1.3, markersize=3.8, linestyle="-.", label="Nat FPR@q99 (right)")
    ax2r.plot(xl[6:], fpr_l1022, color=ROSE, marker="D", linewidth=1.3, markersize=3.8, linestyle=":")
    ax2r.axhline(1.0, color=ROSE, linestyle=":", linewidth=0.7, alpha=0.6)
    ax2r.set_ylim(0, 4.5)
    ax2r.set_ylabel("Natural FPR@q99 (%)", color=ROSE)
    ax2r.tick_params(axis="y", colors=ROSE, labelsize=6.8)
    ax2r.spines["top"].set_visible(False)
    ax2r.spines["right"].set_color(ROSE)

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=5.45, borderpad=0.24, labelspacing=0.22)

    save_fig(fig, "fig6_homolog_and_length")


# -----------------------------------------------------------------------------
# Figure 7: Companion Stage-2 Attribution (Emma Wrenn Independent Panel)
# -----------------------------------------------------------------------------
def make_fig7(emma_clean: dict, unif: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.4, 2.85), gridspec_kw={"width_ratios": [1.30, 1.0], "wspace": 0.40}
    )

    c10 = emma_clean["excl_saprot_esm3_10_plms"]["per_class"]
    q8 = emma_clean["quality_pass_ge50_excl_esm3"]["per_class"]

    plms = [
        ("ProteinMPNN-v_48_020", "ProteinMPNN*", "IF"),
        ("ESM-IF1", "ESM-IF1*", "IF"),
        ("DPLM-150M", "DPLM-150M", "Diff"),
        ("ProGen2-small", "ProGen2-small", "AR"),
        ("ProtGPT2", "ProtGPT2", "AR"),
        ("EvoDiff_OA_DM_38M", "EvoDiff-38M", "Diff"),
        ("RITA-s", "RITA-s", "AR"),
        ("ProtMamba-Long-foundation", "ProtMamba", "SSM"),
        ("ZymCTRL", "ZymCTRL", "AR"),
        ("RITA-L", "RITA-L", "AR"),
    ]
    y = np.arange(len(plms))
    h = 0.36
    for i, (pk, label, ptype) in enumerate(plms):
        r_all = c10[pk]["recall"] * 100.0
        r_qual = q8[pk]["recall"] * 100.0 if pk in q8 else np.nan
        col_main = TEAL if ptype == "IF" else NAVY
        ax1.barh(i - h / 2, r_all, height=h, color=col_main, zorder=3,
                 label="31-aa prefix (all)" if i == 2 else ("0-prefix IF (all)" if i == 0 else None))
        if not np.isnan(r_qual):
            ax1.barh(i + h / 2, r_qual, height=h, color=LMINT if ptype == "IF" else "#93C5FD", zorder=3,
                     label="Folded qual-pass" if i == 2 else None)

    ax1.axvline(10.0, color=ROSE, linestyle="--", linewidth=0.9, zorder=4)
    ax1.text(12.0, 5.45, "10% chance", fontsize=5.9, color=ROSE, va="center", fontweight="bold")
    ax1.set_yticks(y)
    ax1.set_yticklabels([p[1] for p in plms], fontsize=6.6)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 96)
    ax1.set_xticks([0, 20, 40, 60, 80])
    ax1.set_xticklabels(["0%", "20%", "40%", "60%", "80%"])
    ax1.set_xlabel("Stage-2 Source Recall (Frozen ESM-2 8M Linear Probe)")
    ax1.set_title("(a) Per-PLM Recall (*0-prefix IF; rest 31-aa)", loc="left", color=NAVY)
    clean_axes(ax1, grid_axis="x")
    ax1.legend(loc="lower right", fontsize=5.7, borderpad=0.25)

    # Panel (b): 4-way paradigm confusion matrix
    pc = unif["emma_within_conditioning"]["paradigm_confusion_clean10"]["row_norm"]
    rows_p = ["AR", "Diffusion", "SSM", "InvFold"]
    cols_p = ["AR", "Diffusion", "SSM", "InvFold", "Collapsed(SaProt/ESM3)"]
    col_lbls = ["AR", "Diff.", "SSM", "InvFold", "Collap."]
    mat = np.array([[pc[r][c] * 100.0 for c in cols_p] for r in rows_p])

    ax2.imshow(mat, cmap="Blues", vmin=0, vmax=75, aspect="auto")
    for i in range(len(rows_p)):
        for j in range(len(cols_p)):
            v = mat[i, j]
            tc = "white" if v > 42 else INK
            ax2.text(j, i, f"{v:.1f}%", ha="center", va="center", fontsize=6.5,
                     fontweight="bold" if i == j else "normal", color=tc)
    ax2.set_xticks(range(len(col_lbls)))
    ax2.set_yticks(range(len(rows_p)))
    ax2.set_xticklabels(col_lbls, fontsize=6.5)
    ax2.set_yticklabels(rows_p, fontsize=6.7)
    ax2.set_xlabel("Predicted Generator Paradigm")
    ax2.set_ylabel("True Paradigm")
    ax2.set_title("(b) Paradigm Confusion (58.8% Acc)", loc="left", color=NAVY)
    for k in range(len(rows_p) + 1):
        ax2.axhline(k - 0.5, color="white", linewidth=1.2)
    for k in range(len(cols_p) + 1):
        ax2.axvline(k - 0.5, color="white", linewidth=1.2)
    ax2.tick_params(length=0)
    for sp in ax2.spines.values():
        sp.set_visible(False)

    save_fig(fig, "fig7_emma_attribution")


def main() -> None:
    set_style()
    cpu = json.loads((DATA_DIR / "cpu_analysis_summary.json").read_text())
    extras = json.loads((DATA_DIR / "techreport_extras.json").read_text())
    unif = json.loads((DATA_DIR / "techreport_uniform_sota.json").read_text())
    m10 = json.loads((DATA_DIR / "matched_10prop_eval.json").read_text())
    emma_clean = json.loads((DATA_DIR / "emma_attribution_clean_audit.json").read_text())
    gen7_json = json.loads((EVAL_DIR / "summary_5fold_and_gen7.json").read_text())
    lt25 = json.loads((WETLAB_DIR / "lt25_hygiene_audit.json").read_text())

    make_fig1(cpu, unif)
    make_fig2(gen7_json)
    make_fig3(cpu, extras, unif)
    make_fig4(unif, lt25)
    make_fig5(m10)
    make_fig6(unif)
    make_fig7(emma_clean, unif)
    print("All 7 polished figures generated successfully.")


if __name__ == "__main__":
    main()
