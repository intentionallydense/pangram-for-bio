# ProteinLens Report, 1-Pager & Reproducible CPU Analyses

Reproducible scripts, machine-generated data summaries, vector figures, and LaTeX sources for the **ProteinLens** funder 1-pager and technical report (Sylvia Han & Emma Wrenn, Impact First Residency / Arcadia Impact, Dec 2026).

## Layout

- `scripts/audit_emma_dataset.py` — Audits Emma Wrenn's target-matched dataset directly from git (`origin/synthetic-natural/which-plm/matched-dataset`) for sequence quality, mode collapse, prefix structure, ESMFold/TM-score quality subsets, and exact overlap with `v4.4`.
  - Outputs: `data/emma_dataset_audit.json`, `data/emma_dataset_audit.txt`
- `scripts/audit_emma_attribution.py` — Evaluates Emma's Stage-2 attribution OOF predictions across all 12 PLMs, 10 non-collapsed PLMs (excluding `SaProt-IF-650M` and `ESM3-open`), and strictly folded quality-passing designs (`TM >= 0.5, pLDDT >= 70`), plus Stage-1 8M low-FPR baseline metrics.
  - Outputs: `data/emma_attribution_clean_audit.json`
- `scripts/compute_cpu_analyses.py` — Computes multi-operating-point metrics (`AUROC`, `pAUC@2%`, `TPR @ 0.1%, 0.5%, 1%, 2%, 5% FPR`) from `releases/proteinlens-v44-eval/` (`all_arms_oof_v44.tsv`, Option-1 and Option-3 lockboxes), frozen `v4.4` threshold transfer, arm correlations, leave-one-arm-out ensemble ablations, natural FP forensics, and operational base-rate triage math.
  - Outputs: `data/cpu_analysis_summary.json`, `data/cpu_analysis_summary.txt`
- `scripts/make_onepager_figure.py` — Generates the two-panel hero figure (`onepager/fig_onepager_hero.{pdf,png}`) directly from `data/cpu_analysis_summary.json` and `releases/proteinlens-v44-eval/`.
- `onepager/proteinlens_onepager.tex` — LaTeX source for the 1-page executive brief (`onepager/proteinlens_onepager.pdf`).

## Reproducing

```bash
# 1. CPU analyses & audits (uses project .venv)
.venv/bin/python report/scripts/audit_emma_dataset.py
.venv/bin/python report/scripts/audit_emma_attribution.py
.venv/bin/python report/scripts/compute_cpu_analyses.py

# 2. Hero figure (uses nix-shell matplotlib)
nix-shell -p 'python3.withPackages (ps: [ps.matplotlib ps.numpy])' \
  --run "python3 report/scripts/make_onepager_figure.py"

# 3. Compile LaTeX 1-pager via local Nix texlive (offline, reproducible)
nix-shell -p 'texlive.combine { inherit (texlive) scheme-basic xetex fontspec microtype xcolor graphics booktabs tools enumitem pgf tcolorbox environ trimspaces etoolbox hyperref titlesec geometry dejavu oberdiek infwarerr kvoptions ltxcmds pdftexcmds auxhook bigintcalc bitset etexcmds gettitlestring hycolor intcalc kvdefinekeys kvsetkeys letltxmacro pdfescape refcount rerunfilecheck stringenc uniquecounter url atveryend atbegshi; }' \
  --run "cd report/onepager && xelatex -interaction=nonstopmode proteinlens_onepager.tex && xelatex -interaction=nonstopmode proteinlens_onepager.tex"
```
