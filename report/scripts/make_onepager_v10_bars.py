#!/usr/bin/env python3
"""Exact-size, funder-friendly bar chart for proteinlens_onepager_v10.tex.

Strict single-purpose color grammar + Fable 5.2 v10 gutter polish:
  - Navy (dark) / Mint (light): all standard data bars (0.1% vs 1% false positives)
  - Subtle cool-slate band (#F1F6FA): visually groups Real Lab-Tested AI & Agent Designs
  - Rose / soft rose tint: strictly reserved for the single mapped blind spot (ProFam-1, 5%)
  - Green / amber are reserved exclusively for the readiness cards in Section 2.

Reads exact numbers from:
  - report/data/cpu_analysis_summary.json
  - round2/eval_wetlab_llm_v44/lt25_hygiene_audit.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

REPO_ROOT = Path(__file__).resolve().parents[2]
SUMMARY_JSON = REPO_ROOT / "report/data/cpu_analysis_summary.json"
LT25_JSON = REPO_ROOT / "round2/eval_wetlab_llm_v44/lt25_hygiene_audit.json"
OUT = REPO_ROOT / "report/onepager/fig_onepager_v10_bars"

BLEED = 4
INNER_W = 261.3
INNER_H = float(sys.argv[1]) if len(sys.argv) > 1 else 223.0
W, H = (INNER_W + 2 * BLEED) / 72.27, INNER_H / 72.27
TITLE, SUB, BODY, SMALL = 8.0, 5.6, 6.9, 6.2

NAVY, MINT = "#0F3D5E", "#88CFC4"
AVG_DARK, AVG_LT = "#3B6684", "#A9DBD3"
GROUP_BG = "#F1F6FA"
ROSE, LROSE, ROSEBG = "#C84B31", "#F2B5A8", "#FEF2F2"
INK, SLATE, MUTED, RULE = "#0F172A", "#334155", "#64748B", "#CBD5E1"


def main() -> None:
    summary = json.loads(SUMMARY_JSON.read_text())
    lt25 = json.loads(LT25_JSON.read_text())
    per_gen = summary["option1_unseen_lockbox"]["per_generator"]["raw"]
    nonhom_vals = [
        per_gen[k]["3stratum"]["tpr@1%"] * 100.0
        for k in per_gen
        if k != "profam_1_homolog"
    ]
    nonhom_min, nonhom_max = min(nonhom_vals), max(nonhom_vals)
    avg7_1 = summary["option1_unseen_lockbox"]["macro_nonhomolog7"]["raw"]["3stratum"]["tpr@1%"] * 100.0
    avg7_01 = summary["option1_unseen_lockbox"]["macro_nonhomolog7"]["raw"]["3stratum"]["tpr@0.1%"] * 100.0

    # Group A: Real-world lab-tested & frontier LLM-agent designs (all strict <25%-ID)
    grp_a = [
        (
            "6 Frontier Agents",
            f"Multi-agent contest (n={lt25['pb_llm_multi_agents (6 LLMs)']['n_clean_lt25']})",
            lt25["pb_llm_multi_agents (6 LLMs)"]["clean_lt25"]["tpr_q99"] * 100.0,
            lt25["pb_llm_multi_agents (6 LLMs)"]["clean_lt25"]["tpr_q999"] * 100.0,
            "agent",
        ),
        (
            "Claude Binders",
            f"Lab-confirmed hits (n={lt25['  Anthropic confirmed_binders']['n_clean_lt25']})",
            lt25["  Anthropic confirmed_binders"]["clean_lt25"]["tpr_q99"] * 100.0,
            lt25["  Anthropic confirmed_binders"]["clean_lt25"]["tpr_q999"] * 100.0,
            "agent",
        ),
        (
            "All 8 AI Agents",
            f"All lab designs (n={lt25['ALL_LLM_ORCHESTRATED']['n_clean_lt25']:,})",
            lt25["ALL_LLM_ORCHESTRATED"]["clean_lt25"]["tpr_q99"] * 100.0,
            lt25["ALL_LLM_ORCHESTRATED"]["clean_lt25"]["tpr_q999"] * 100.0,
            "agent",
        ),
        (
            "AlphaProteo",
            f"DeepMind closed (n={lt25['PB AlphaProteo (unseen)']['n_clean_lt25']})",
            lt25["PB AlphaProteo (unseen)"]["clean_lt25"]["tpr_q99"] * 100.0,
            lt25["PB AlphaProteo (unseen)"]["clean_lt25"]["tpr_q999"] * 100.0,
            "agent",
        ),
    ]

    # Group B: Blind test on 8 never-seen open design tools
    grp_b = [
        (
            "De Novo Design",
            "BoltzGen (unseen)",
            per_gen["boltzgen_denovo"]["3stratum"]["tpr@1%"] * 100.0,
            per_gen["boltzgen_denovo"]["3stratum"]["tpr@0.1%"] * 100.0,
            "lockbox",
        ),
        (
            "Structure-Based",
            "SolubleMPNN (unseen)",
            per_gen["soluble_mpnn"]["3stratum"]["tpr@1%"] * 100.0,
            per_gen["soluble_mpnn"]["3stratum"]["tpr@0.1%"] * 100.0,
            "lockbox",
        ),
        (
            "7-Tool Blind Avg",
            f"7 de novo tools ({nonhom_min:.0f}–{nonhom_max:.0f}%)",
            avg7_1,
            avg7_01,
            "avg",
        ),
        (
            "Family Edits",
            "ProFam-1 (unseen)",
            per_gen["profam_1_homolog"]["3stratum"]["tpr@1%"] * 100.0,
            per_gen["profam_1_homolog"]["3stratum"]["tpr@0.1%"] * 100.0,
            "gap",
        ),
    ]

    y_pos = []
    y_sub_a = 0.0
    y_cur = 0.86
    for item in grp_a:
        y_pos.append((y_cur, item))
        y_cur += 1.0
    y_sub_b = y_cur + 0.25
    y_cur = y_sub_b + 0.86
    for item in grp_b:
        y_pos.append((y_cur, item))
        y_cur += 1.0
    y_max = y_cur - 0.48

    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
    fig = plt.figure(figsize=(W, H))
    px = lambda pt: pt / (W * 72)
    py = lambda pt: pt / (H * 72)

    left, right, top, bottom = px(89), 1 - px(53), 1 - py(28), py(21)
    ax = fig.add_axes([left, bottom, right - left, top - bottom])
    ax.set_xlim(0, 100)
    ax.set_ylim(y_max, -0.45)
    trans = ax.get_yaxis_transform()
    ax_w = (right - left) * W * 72
    fx = lambda pt: pt / ax_w
    x_label = -left * W * 72 / ax_w
    x_end = 1 + (1 - right) * W * 72 / ax_w

    fig.text(px(BLEED), 1 - py(4.5), "Blind Test: Real AI Agents & Unseen Tools", fontsize=TITLE,
             fontweight="bold", color=NAVY, va="center_baseline", ha="left")
    ly = 1 - py(17.0)
    for x, c, t in ((px(BLEED), MINT, "Light: 1% false positives (bold)"),
                    (px(BLEED + 124), NAVY, "Dark: 0.1% false positives (in parens)")):
        fig.add_artist(Rectangle((x, ly - py(2.9)), px(5.8), py(5.8), color=c, lw=0))
        fig.text(x + px(9.0), ly, t, fontsize=SMALL - 0.15, color=SLATE, va="center_baseline")

    # Subtle cool-blue tint behind Group A
    y_a_top = -0.42
    y_a_bot = y_pos[len(grp_a) - 1][0] + 0.56
    ax.add_patch(Rectangle((x_label, y_a_top), x_end - x_label, y_a_bot - y_a_top, transform=trans,
                           color=GROUP_BG, lw=0, clip_on=False, zorder=0))

    # Known-gap row: full-width soft rose band
    y_gap = y_pos[-1][0]
    ax.add_patch(Rectangle((x_label, y_gap - 0.50), x_end - x_label, 1.0, transform=trans,
                           color=ROSEBG, lw=0, clip_on=False, zorder=0))

    ax.text(x_label + fx(BLEED), y_sub_a, "REAL LAB-TESTED AI & AGENT DESIGNS (STRICT NOVEL TEST)",
            transform=trans, fontsize=SUB, fontweight="bold", color=NAVY, va="center", ha="left", zorder=5)
    ax.text(x_label + fx(BLEED), y_sub_b, "NEVER-SEEN OPEN DESIGN TOOLS (8-TOOL BLIND BENCHMARK)",
            transform=trans, fontsize=SUB, fontweight="bold", color=SLATE, va="center", ha="left", zorder=5)

    y_a0, y_a1 = y_pos[0][0] - 0.42, y_pos[len(grp_a) - 1][0] + 0.44
    y_b0, y_b1 = y_pos[len(grp_a)][0] - 0.42, y_pos[-2][0] + 0.44
    for g in (25, 50, 75, 100):
        ax.plot([g, g], [y_a0, y_a1], color="#D6E2EC", lw=0.5, ls=(0, (1, 2)), zorder=1)
        ax.plot([g, g], [y_b0, y_b1], color=RULE, lw=0.5, ls=(0, (1, 2)), zorder=1)
    ax.plot([0, 0], [y_a0, y_a1], color="#94A3B8", lw=0.8, zorder=5, clip_on=False)
    ax.plot([0, 0], [y_b0, y_gap + 0.46], color="#94A3B8", lw=0.8, zorder=5, clip_on=False)

    for y, (name, tag, v1, v01, kind) in y_pos:
        if kind == "gap":
            c_dark, c_lt, c_txt, c_tag = ROSE, LROSE, ROSE, ROSE
        elif kind == "avg":
            c_dark, c_lt, c_txt, c_tag = AVG_DARK, AVG_LT, NAVY, SLATE
        else:
            c_dark, c_lt, c_txt, c_tag = NAVY, MINT, INK, MUTED

        ax.barh(y, v1, height=0.52, color=c_lt, zorder=3)
        ax.barh(y, v01, height=0.52, color=c_dark, zorder=4)
        ax.text(x_label + fx(BLEED), y - 0.01, name, transform=trans, fontsize=BODY,
                fontweight="bold" if kind == "avg" else "normal",
                color=c_txt, va="bottom", ha="left")
        ax.text(x_label + fx(BLEED), y + 0.08, tag, transform=trans, fontsize=SMALL - 0.7,
                color=c_tag, va="top", ha="left")

        if kind == "gap":
            ax.text(v1 + 3, y, f"{v1:.0f}% (mapped blind spot)", fontsize=BODY,
                    fontweight="bold", color=ROSE, va="center_baseline")
        else:
            ax.text(x_end - fx(BLEED + 24), y, f"{v1:.0f}%", transform=trans, fontsize=BODY,
                    fontweight="bold", color=INK, va="center_baseline", ha="right")
            ax.text(x_end - fx(BLEED), y, f"({v01:.0f}%)", transform=trans, fontsize=BODY - 0.2,
                    color=MUTED, va="center_baseline", ha="right")

    ax.set_yticks([])
    ax.set_xticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    ax.tick_params(axis="x", length=0, pad=2.8, labelsize=SMALL, labelcolor=MUTED)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.text(left, 0, "AI proteins caught",
             fontsize=SMALL, color=SLATE, va="bottom", ha="left")

    fig.savefig(OUT.with_suffix(".pdf"))
    fig.savefig(OUT.with_suffix(".png"), dpi=300)
    print(f"Wrote {OUT}.pdf and {OUT}.png (INNER_W={INNER_W}pt, INNER_H={INNER_H}pt)")


if __name__ == "__main__":
    main()
