#!/usr/bin/env python3
"""Download and assemble clean manifests/FASTAs for wet-lab LLM-orchestrated & BDT proteins.

Sources (both public, ungated Parquet datasets on Hugging Face):
  1. Anthropic/claude-protein-binder-design (CC-BY-4.0, 1,440 LLM-orchestrated de novo binders)
  2. adaptyvbio/proteinbase (ODC-BY, v2026-12-01, 4,280 experimentally characterized proteins)

Outputs under round2/eval_wetlab_llm_v44/:
  - wetlab_llm_manifest.tsv   (one row per valid single-chain AA20 sequence, full provenance)
  - wetlab_llm_sequences.fasta
  - input_summary.json
"""
from __future__ import annotations

import collections
import csv
import hashlib
import io
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import pyarrow.parquet as pq
import requests

AA20 = set("ACDEFGHIKLMNPQRSTVWY")

PROJECT_DIR = Path(__file__).resolve().parent.parent
OUT_DIR = PROJECT_DIR / "round2" / "eval_wetlab_llm_v44"

ANTHROPIC_DESIGN_URL = (
    "https://huggingface.co/datasets/Anthropic/claude-protein-binder-design/"
    "resolve/main/data/tables/design_summary.parquet"
)
ANTHROPIC_PROV_URL = (
    "https://huggingface.co/datasets/Anthropic/claude-protein-binder-design/"
    "resolve/main/data/tables/insilico/provenance_summary.parquet"
)
PROTEINBASE_TREE_URL = (
    "https://huggingface.co/api/datasets/adaptyvbio/proteinbase/tree/main/data"
)

PB_MULTI_LLM_AUTHORS = {
    "claude-sonnet-4-6-agents",
    "gpt-5-2-agents",
    "gemini-3-1-pro-agents",
    "qwen-3-5-plus-agents",
    "grok-4-1-fast-agents",
    "glm-5-agents",
}

PB_LLM_METHOD_KEYWORDS = ("llm-guided", "llm-agent")


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def clean_str(v: Any) -> str:
    if v is None:
        return ""
    s = str(v).replace("\t", " ").replace("\n", " ").replace("\r", " ").strip()
    return s


def summarize_pb_evals(evals: List[Dict[str, Any]] | None) -> Dict[str, str]:
    if not evals:
        return {
            "wetlab_expressed": "",
            "wetlab_binding": "",
            "wetlab_strength": "",
            "wetlab_kd_nM": "",
            "pb_targets": "",
        }
    exp_vals = []
    bind_vals = []
    strengths = []
    kds = []
    targets = set()
    for ev in evals:
        if ev.get("type") != "experimental":
            continue
        m = (ev.get("metric") or "").lower()
        val = ev.get("value")
        tgt = ev.get("target") or ""
        if tgt:
            targets.add(tgt)
        if m == "expressed" and val in ("true", "false"):
            exp_vals.append(val == "true")
        elif m == "binding" and val in ("true", "false"):
            bind_vals.append(val == "true")
        elif m == "binding_strength" and val:
            strengths.append(str(val))
        elif m in ("kd", "kd_1to1") and val not in (None, ""):
            try:
                f = float(val)
                unit = (ev.get("unit") or "").lower()
                # Normalize to nM if M/uM/pM specified
                if unit == "m":
                    f *= 1e9
                elif unit in ("um", "µm"):
                    f *= 1e3
                elif unit == "pm":
                    f *= 1e-3
                if f > 0:
                    kds.append(f)
            except Exception:
                pass

    strength_order = {"Strong": 3, "Medium": 2, "Weak": 1, "None": 0}
    best_strength = ""
    if strengths:
        best_strength = max(strengths, key=lambda x: strength_order.get(x, -1))

    return {
        "wetlab_expressed": "" if not exp_vals else ("True" if any(exp_vals) else "False"),
        "wetlab_binding": "" if not bind_vals else ("True" if any(bind_vals) else "False"),
        "wetlab_strength": best_strength,
        "wetlab_kd_nM": f"{min(kds):.4g}" if kds else "",
        "pb_targets": ",".join(sorted(targets)),
    }


def classify_pb_cohort(author: str, method: str) -> str:
    a = author.lower()
    m = method.lower()
    if a == "anthropic":
        return "pb_llm_anthropic"
    if a in PB_MULTI_LLM_AUTHORS:
        return "pb_llm_multi_agents"
    if any(kw in m for kw in PB_LLM_METHOD_KEYWORDS):
        return "pb_llm_community_method"
    if not m:
        return "pb_untagged_or_control"
    return "pb_human_bdt"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    raw_dir = OUT_DIR / "raw_parquet"
    raw_dir.mkdir(exist_ok=True)

    print("[build] downloading Anthropic/claude-protein-binder-design tables...")
    r_des = requests.get(ANTHROPIC_DESIGN_URL, timeout=120)
    r_des.raise_for_status()
    r_prv = requests.get(ANTHROPIC_PROV_URL, timeout=120)
    r_prv.raise_for_status()
    (raw_dir / "anthropic_design_summary.parquet").write_bytes(r_des.content)
    (raw_dir / "anthropic_provenance_summary.parquet").write_bytes(r_prv.content)

    t_des = pq.read_table(io.BytesIO(r_des.content))
    t_prv = pq.read_table(io.BytesIO(r_prv.content))
    prov_by_uuid = {row["uuid"]: row for row in t_prv.to_pylist()}

    print("[build] downloading adaptyvbio/proteinbase snapshot...")
    tree = requests.get(PROTEINBASE_TREE_URL, timeout=60).json()
    pb_files = [f for f in tree if f.get("path", "").endswith(".parquet")]
    assert pb_files, f"No parquet files found in {PROTEINBASE_TREE_URL}"
    pb_path = pb_files[0]["path"]
    pb_url = f"https://huggingface.co/datasets/adaptyvbio/proteinbase/resolve/main/{pb_path}"
    r_pb = requests.get(pb_url, timeout=120)
    r_pb.raise_for_status()
    (raw_dir / "proteinbase_proteins.parquet").write_bytes(r_pb.content)
    t_pb = pq.read_table(io.BytesIO(r_pb.content))

    rows: List[Dict[str, str]] = []
    skipped: List[Dict[str, str]] = []
    anth_seqs = set()

    # 1. Anthropic designs
    for rec in t_des.to_pylist():
        seq = (rec.get("sequence") or "").strip().upper()
        uid = clean_str(rec.get("uuid"))
        if not seq or set(seq) - AA20:
            skipped.append({"source": "anthropic_hf", "id": uid, "reason": "non_aa20"})
            continue
        anth_seqs.add(seq)
        prv = prov_by_uuid.get(rec.get("uuid"), {})
        bf = rec.get("binder_final")
        kd = rec.get("kd_nM_final")
        esmc_ll = prv.get("prov_esmc_log_likelihood")
        rows.append({
            "seq_id": f"anth__{uid}",
            "source_dataset": "anthropic_claude_binders",
            "cohort": "anthropic_claude_binders",
            "is_llm_orchestrated": "1",
            "llm_agent": clean_str(rec.get("design_model")),
            "campaign_or_author": clean_str(rec.get("campaign")),
            "target": clean_str(rec.get("target")),
            "backbone_method": clean_str(rec.get("generator")),
            "seq_design_method": clean_str(rec.get("sequence_design_method")),
            "opt_rounds": clean_str(rec.get("n_optimization_rounds")),
            "opt_strategy": clean_str(prv.get("prov_optimization_strategy_class")),
            "final_seq_step": clean_str(prv.get("prov_final_sequence_step")),
            "esmc_ll_at_selection": f"{float(esmc_ll):.4f}" if esmc_ll is not None else "",
            "wetlab_expressed": "True" if rec.get("adaptyv_expression") else "",
            "wetlab_binding": "" if bf is None else ("True" if bf else "False"),
            "wetlab_strength": clean_str(rec.get("vendor_agreement")),
            "wetlab_kd_nM": f"{float(kd):.4g}" if kd is not None else "",
            "raw_name": clean_str(rec.get("full_name")),
            "seq_len": str(len(seq)),
            "sequence": seq,
        })

    # 2. Proteinbase proteins
    overlap_with_anth = 0
    for rec in t_pb.to_pylist():
        seq = (rec.get("sequence") or "").strip().upper()
        pid = clean_str(rec.get("id"))
        if not seq or set(seq) - AA20:
            skipped.append({"source": "proteinbase", "id": pid, "reason": "non_aa20_or_multichain"})
            continue
        if seq in anth_seqs:
            overlap_with_anth += 1
            skipped.append({"source": "proteinbase", "id": pid, "reason": "exact_dup_of_anthropic"})
            continue
        author = clean_str(rec.get("author"))
        method = clean_str(rec.get("designMethod"))
        cohort = classify_pb_cohort(author, method)
        is_llm = "1" if cohort.startswith("pb_llm_") else "0"
        ev_sum = summarize_pb_evals(rec.get("evaluations"))
        rows.append({
            "seq_id": f"pb__{pid}",
            "source_dataset": "adaptyv_proteinbase",
            "cohort": cohort,
            "is_llm_orchestrated": is_llm,
            "llm_agent": author if is_llm == "1" else "",
            "campaign_or_author": author,
            "target": ev_sum["pb_targets"],
            "backbone_method": method,
            "seq_design_method": method,
            "opt_rounds": "",
            "opt_strategy": "",
            "final_seq_step": "",
            "esmc_ll_at_selection": "",
            "wetlab_expressed": ev_sum["wetlab_expressed"],
            "wetlab_binding": ev_sum["wetlab_binding"],
            "wetlab_strength": ev_sum["wetlab_strength"],
            "wetlab_kd_nM": ev_sum["wetlab_kd_nM"],
            "raw_name": clean_str(rec.get("name")),
            "seq_len": str(len(seq)),
            "sequence": seq,
        })

    fieldnames = list(rows[0].keys())
    tsv_path = OUT_DIR / "wetlab_llm_manifest.tsv"
    with tsv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, delimiter="\t")
        w.writeheader()
        w.writerows(rows)

    fa_path = OUT_DIR / "wetlab_llm_sequences.fasta"
    with fa_path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(f">{r['seq_id']} cohort={r['cohort']} llm={r['is_llm_orchestrated']} len={r['seq_len']}\n")
            f.write(r["sequence"] + "\n")

    cohort_counts = collections.Counter(r["cohort"] for r in rows)
    llm_counts = collections.Counter(r["is_llm_orchestrated"] for r in rows)
    len_buckets = collections.Counter(
        "<50" if int(r["seq_len"]) < 50 else ("50_120" if int(r["seq_len"]) <= 120 else "121_500")
        for r in rows
    )

    summary = {
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "n_total_valid": len(rows),
        "n_skipped": len(skipped),
        "skipped_examples": skipped[:10],
        "overlap_pb_with_anthropic": overlap_with_anth,
        "by_cohort": dict(cohort_counts),
        "by_is_llm_orchestrated": dict(llm_counts),
        "by_len_bucket": dict(len_buckets),
        "sha256": {
            "anthropic_design_summary.parquet": sha256_bytes(r_des.content),
            "anthropic_provenance_summary.parquet": sha256_bytes(r_prv.content),
            "proteinbase_proteins.parquet": sha256_bytes(r_pb.content),
            "wetlab_llm_manifest.tsv": sha256_bytes(tsv_path.read_bytes()),
            "wetlab_llm_sequences.fasta": sha256_bytes(fa_path.read_bytes()),
        },
    }
    (OUT_DIR / "input_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
