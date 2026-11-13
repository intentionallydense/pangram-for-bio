# Architecture coverage of the 11-model generator set vs. pLM SOTA (Nov 2026)

**Author:** claude (Opus 4.8), for sylvestris · **Date:** 2026-11-12
**Provenance:** web research (sources at bottom) + project context
(`round2/gen_*.py`, `sequences_round2/`, `sequences_wave3/`,
memory `wave3-fitting-and-vast`). Desk analysis, no new compute.
**Scope note:** anchored on the clean **round-2 / round-3 (wave3)**
regenerations (strict-EOS, Q(L)-matched). The round-1 `sequences/` survey
(ESM-3 A/L collapse, truncation caps, pangram-coverage numbers) is *not* used
as evidence — those were generation-regime artifacts since fixed.

**Motivating result (ours):** held-out detectors generalize across unseen
generators (residualized AUROC ~0.71–0.82) **except `protmamba_base`**, which
collapses to chance in every held-out test (within-wave LOMO, pilot→wave3,
round2→wave3) yet is perfectly learnable when trained *on* ProtMamba
(0.966 vs DarkMatter). Conclusion already on record: ProtMamba has a real
synthetic signature that simply **lives in a different region of ESM2 space**
than the Transformer-family generators. If architecture determines the ESM2
fingerprint, then **coverage must be counted per inductive-bias family, with
enough members per family that the detector learns the family signature rather
than one model's quirks** — not by raw model count.

---

## 1. What the models actually are (by inductive bias)

Across round-2 + round-3 the dataset spans **11 distinct architectures**
(round-2 baselines = 6 models × 1000: ESM-3_Open, ESM-IF1, EvoDiff,
ProteinMPNN, ProtGPT2, SaProt; wave3/round-3 = the AR+diffusion+SSM families at
multiple scales: ProGen2 s/l/xl, RITA m/xl, ZymCTRL, ProtMamba, DPLM 150M/650M,
EvoDiff 38M/640M). For fingerprint purposes what matters is not the model count
but the **generative mechanism** (how the next-residue distribution is produced)
and the **backbone operator** (attention / conv / SSM / GNN). Mapped:

| # | Model | Scale | Generative mechanism | Backbone operator | Conditioning |
|---|-------|-------|----------------------|-------------------|--------------|
| 1 | ProGen2 | 2.7B | Left→right autoregressive | Transformer decoder (causal attn) | unconditional / tag |
| 2 | RITA | 1.2B | Left→right autoregressive | Transformer decoder (ALiBi) | unconditional |
| 3 | ZymCTRL | 738M | Left→right autoregressive | Transformer decoder (CTRL-style) | EC-number control tag |
| 4 | ProtGPT2 | 738M | Left→right autoregressive | Transformer decoder (GPT-2) | unconditional |
| 5 | **ProtMamba** | 107M | Fill-in-the-middle AR/masked | **State-space model (Mamba)** | homolog set (sequences-of-sequences) |
| 6 | ESM-3_Open | 1.4B | Iterative masked generation | Multimodal Transformer (seq+struct+fn tokens) | masked / multimodal (usable in round-2: resid AUROC ~0.65–0.70) |
| 7 | ESM-IF1 | — | Autoregressive inverse folding | **GVP-GNN encoder + AR decoder** | 3D backbone |
| 8 | ProteinMPNN | — | Autoregressive inverse folding | **Message-passing GNN** | 3D backbone |
| 9 | SaProt | 650M | Masked LM | Transformer MLM over **Foldseek 3Di structure tokens** | structure-aware |
| 10 | DPLM | 150M/650M | **Discrete (absorbing) diffusion** | Transformer (ESM2 backbone) | unconditional |
| 11 | EvoDiff | 38M/640M | **Order-agnostic diffusion (OADM)** | **Dilated CNN (CARP backbone)** | unconditional |

Collapsing to inductive-bias families:

| Family | Members | Count |
|--------|---------|-------|
| **A. Dense AR Transformer decoder** | ProGen2, RITA, ZymCTRL, ProtGPT2 | **4** |
| **B. Discrete diffusion** | DPLM (transformer bb), EvoDiff (conv bb) | **2** (2 backbones) |
| **C. State-space / Mamba** | ProtMamba | **1** ⚠ |
| **D. Masked / multimodal generative Tf** | ESM-3_Open | **1** (usable in round-2) |
| **E. Structure-conditioned (inverse folding)** | ProteinMPNN, ESM-IF1, SaProt | **3** |

**Headline:** 11 architectures are really ~5 generative families, sampled very
unevenly (4 / 2 / 1 / 1 / 3). The one-member family (**C, SSM**) is *exactly*
the family that broke transfer. Family D (masked/multimodal) is also a singleton
— ESM-3 is usable in round-2 (resid AUROC ~0.65–0.70, not the round-1 collapse),
but a single member still can't teach a *family* signature.

**wave3/round-3 did not fix this.** wave3 added *scale/protocol* within families
already present (DPLM 150M+650M, EvoDiff 38M+640M, ProGen2 s/l/xl, RITA m/xl) —
useful for robustness *within* a family, but it adds **no new architecture
family**, and it contained **no structure models** (family E was round-2 only).
Note: wave3's `evo_38m`/`evo_640m` are **EvoDiff** (those are its exact OADM
sizes), *not* Evo/Evo2 the StripedHyena genomic model — a tempting name
collision to avoid in the writeup.

---

## 2. The current pLM SOTA landscape (Nov 2026)

The field clusters into the same mechanism families, plus a few the set misses:

**Autoregressive decoder (dense).** Still the generation workhorse: ProGen2,
RITA, ProtGPT2, ZymCTRL, xTrimoPGLM. **Covered (4×).**

**Autoregressive — sparse Mixture-of-Experts.** **ProGen3** (Profluent, Apr 2025):
sparse-MoE Transformer, compute-optimal scaling laws for pLMs, 112M→46B,
trained on 3.4B proteins / 1.1T tokens, activates ~27% of params per pass, adds
a GLM span-infilling objective. Released publicly in 6 scales (112M–3B).
**Not covered** — frontier dense→sparse shift; distinct activation pattern.

**Family / retrieval-augmented AR.** **PoET / PoET-2**: "sequences-of-sequences,"
generate conditioned on a retrieved family (within-seq causal, between-seq
order-invariant); PoET-2 adds an MLM objective. ProtMamba is the only set member
in this *conditioning* regime, and it's also the SSM singleton. **Not covered
as a Transformer realization.**

**Discrete diffusion (sequence).** DPLM, EvoDiff, AMix-2 (May 2026 — reports
diffusion backbone beating matched-data AR on design). **Covered (2×, two
backbones).**

**Multimodal diffusion / generation (sequence+structure co-generation).**
**DPLM-2 / DPLM-2.1** (ICLR 2025): co-generates sequence and 3D structure,
folding/inverse-folding/scaffolding; **ESM3** is the other pole. The set has
seq-only DPLM and a (broken) ESM-3, but **no working multimodal co-generator.**

**State-space / long-context.** ProtMamba (Mamba), LC-PLM BiMamba-S
(8k+ residue extrapolation); **Evo / Evo2** (StripedHyena-2 multi-hybrid:
short-explicit + medium-regularized + long-implicit Hyena operators + sparse
attention; 7B/40B, DNA but models protein-coding regions, fully open weights).
**Covered by exactly 1 (ProtMamba).** ⚠ This is the demonstrated blind spot.

**Modern efficient encoders (MLM, representation-first).** ESM C / ESM Cambrian
(300M ≈ ESM2-650M, 600M ≈ ESM2-3B, 6B > best ESM2), AMPLIFY. Generation-second;
relevant only if you want MLM-sampled sets. **Low priority** for a generation
dataset, but note the *detector itself* is ESM2 — a set generated by a newer
encoder would be a clean fingerprint test.

**Structure-first (backbone) + flow matching.** RFdiffusion, Chroma, Multiflow,
Proteína (atomistic flow). Sequence is a byproduct of structure. The set's
inverse-folding trio (E) already represents the structure→sequence direction;
true structure-first generators are a *different* axis you may or may not want
in a sequence-detection dataset.

---

## 3. Coverage verdict

**Well covered:** dense AR Transformers (over-sampled, 4×), sequence discrete
diffusion (2× across two backbones), structure-conditioned inverse folding (3×).

**Fragile / missing — ranked by how directly it maps to the ProtMamba result:**

1. **SSM / Mamba family has one member, and that member is the evader.** ⚠⚠
   You cannot learn a *family* signature from n=1; the detector memorizes
   ProtMamba, not "SSM-ness," which is exactly why held-out SSM collapses. This
   is the single highest-value gap. **Fix: ≥2 more SSM/long-conv generators.**
   Candidates: Evo/Evo2 (StripedHyena, open), LC-PLM BiMamba, or another Mamba
   pLM checkpoint. If a *second, architecturally distinct* SSM generator also
   evades a detector trained on the others, that confirms a family-level
   (not model-level) blind spot — a publishable finding and the right thing to
   patch in the training pool.

2. **Masked/multimodal family D is a singleton (ESM-3 only).** ⚠
   ESM-3 is usable in round-2 now, but n=1 — add a second iterative-unmasking /
   multimodal generator (**DPLM-2**, or ESM-3 at a second regime/scale) so the
   detector can learn the mechanism, not the model. Iterative-unmasking
   generation is a distinct mechanism likely to sit in its own ESM2 region.

3. **Sparse-MoE AR (ProGen3) — frontier, unrepresented.** Medium. Still a
   Transformer decoder so it may land near the dense-AR cluster, but MoE routing
   + GLM infilling is worth one probe; open 112M–3B weights make it cheap.

4. **Family/retrieval-augmented AR (PoET-2).** Medium. Tests whether the
   *conditioning regime* (homolog-set) rather than the *backbone* is what pushes
   ProtMamba off-manifold — a clean confound to resolve: is the ProtMamba
   fingerprint from Mamba, or from homolog-set conditioning? A Transformer
   trained the same way (PoET) would separate the two.

5. **Newer-encoder MLM sets (ESM C / AMPLIFY).** Low, but a cheap sanity probe
   since the detector is ESM2-based.

**Methodological point for the final dataset:** stop counting coverage by model.
Count it by (generative mechanism × backbone operator × conditioning regime),
and require **≥2–3 architecturally distinct members per cell you care about**.
The ProtMamba result is the proof that a cell with one member is a latent
blind spot, not coverage.

---

## 4. Suggested concrete adds (if round-3 budget allows)

Priority order, each chosen to fill a *mechanism* cell, not add same-family mass:

- **Evo2 (StripedHyena-2)** — 2nd SSM/hybrid; open; de-fragilizes the evader family.
- **A 2nd distinct Mamba pLM or LC-PLM** — 3rd SSM point; tests family-level signal.
- **DPLM-2** (or a clean ESM-3 re-run) — fills the empty masked/multimodal cell.
- **ProGen3-3B** (open) — sparse-MoE AR probe.
- **PoET / PoET-2** — disentangles Mamba-backbone vs homolog-set conditioning.

Confounds to watch (same discipline as the round2→wave3 N/C-trim control): hold
length / AA-composition / ESM2-norm fixed across new cells so a "new family"
fingerprint isn't just a generation-regime artifact (truncation caps, temp).

---

## Sources

- ESM Cambrian / ESM C — https://evolutionaryscale.ai/blog/esm-cambrian ; model cards https://huggingface.co/EvolutionaryScale/esmc-600m-2024-12
- ProGen3 (sparse-MoE AR, scaling laws) — https://www.biorxiv.org/content/10.1101/2025.04.15.649055
- ProtMamba (Mamba SSM, homology-aware) — https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12206526/
- DPLM-2 / DPLM-2.1 (multimodal diffusion) — https://arxiv.org/html/2410.13782v1 ; https://bytedance.github.io/dplm/dplm-2.1
- EvoDiff (OADM, CARP dilated-conv backbone, 38M/640M) — https://elifesciences.org/reviewed-preprints/112029
- PoET / PoET-2 (sequences-of-sequences, family-conditioned AR) — https://arxiv.org/abs/2306.06156
- Evo 2 (StripedHyena-2, 7B/40B, open) — https://arcinstitute.org/manuscripts/Evo2.pdf
- ProteinBench (generative eval: quality/novelty/diversity/robustness) — https://arxiv.org/pdf/2409.06744
- Elucidating the Design Space of Multimodal pLMs (ESM3 vs DPLM-2) — https://arxiv.org/html/2504.11454v3
- Generative protein design survey (Mar 2026; data-leakage caveats) — https://arxiv.org/html/2603.26378v1
- Transformer-pLM review (Jul 2025) — https://arxiv.org/pdf/2507.13646
