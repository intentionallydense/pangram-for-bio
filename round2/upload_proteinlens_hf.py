#!/usr/bin/env python3
"""Upload ProteinLens v4.4 private model + evaluation repos to HuggingFace and group them in one Collection.

Launch via (never prints or logs token):
    with-secret huggingface_token -- uv run --with huggingface-hub python3 round2/upload_proteinlens_hf.py
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import List, Tuple

ROOT = Path("/home/iodide/projects/pangram-bio")
RELEASES = ROOT / "releases"

UPLOAD_TARGETS: List[Tuple[str, str, Path, str]] = [
    (
        "sylvestris/proteinlens-esm2-3b-v44",
        "model",
        RELEASES / "proteinlens-esm2-3b-v44",
        "Upload ProteinLens ESM-2 3B v4.4 (5-fold frozen + LoRA r=4 + Fold-0 r=2,8 + eval scores)",
    ),
    (
        "sylvestris/proteinlens-esmc-600m-v44",
        "model",
        RELEASES / "proteinlens-esmc-600m-v44",
        "Upload ProteinLens ESMC-600M v4.4 (5-fold frozen + LoRA r=8,16 + Fold-0 r=4,32 + eval scores)",
    ),
    (
        "sylvestris/proteinlens-v44-eval",
        "dataset",
        RELEASES / "proteinlens-v44-eval",
        "Update ProteinLens v4.4 eval archive with Option-1 (8/8 unseen generators) & Option-3 lockbox evaluations",
    ),
]

COLLECTION_NAMESPACE = "sylvestris"
COLLECTION_TITLE = "ProteinLens v4.4"
COLLECTION_DESC = (
    "Cross-paradigm synthetic protein detectors (ESM-2 3B, ESMC-600M, ProGen3-3B, ESM-2 650M) "
    "& v4.4 5-fold / 7-gen eval archive (0.7972 SOTA)."
)
COLLECTION_ITEMS: List[Tuple[str, str, str]] = [
    ("sylvestris/proteinlens-esm2-3b-v44", "model", "Flagship ESM-2 3B (Frozen + LoRA r=4; 0.7972 5-Way SOTA)"),
    ("sylvestris/proteinlens-esmc-600m-v44", "model", "Flagship ESMC-600M (Frozen + LoRA r=8,16; 0.7642 2-Way)"),
    ("sylvestris/proteinlens-progen3-3b-v44", "model", "Causal AR ProGen3-3B Frozen (orthogonal cross-paradigm arm)"),
    ("sylvestris/proteinlens-esm2-650m-v44", "model", "Lightweight ESM-2 650M baseline (Frozen + LoRA r=2,4,8)"),
    ("sylvestris/proteinlens-v44-eval", "dataset", "Complete v4.4 evaluation scores & 99,543-row OOF predictions"),
]


def main() -> None:
    ap = argparse.ArgumentParser(description="Upload ProteinLens v4.4 releases to HuggingFace (private by default).")
    ap.add_argument("--dry-run", action="store_true", help="Verify local release dirs and print planned actions only.")
    ap.add_argument("--public", action="store_true", help="Create repos/collection as public instead of private.")
    ap.add_argument("--collection-only", action="store_true", help="Skip folder uploads and only create/update the HF Collection.")
    ap.add_argument("--targets", type=str, default="all", help="Comma-separated substring filter on repo_id (e.g. 'eval' or 'all').")
    args = ap.parse_args()
    is_private = not args.public

    if args.targets.strip().lower() == "all":
        selected_targets = list(UPLOAD_TARGETS)
    else:
        want = [t.strip().lower() for t in args.targets.split(",") if t.strip()]
        selected_targets = [t for t in UPLOAD_TARGETS if any(w in t[0].lower() for w in want)]
        if not selected_targets:
            raise ValueError(f"No UPLOAD_TARGETS matched --targets={args.targets!r}")

    for repo_id, repo_type, local_dir, _msg in selected_targets:
        if not local_dir.is_dir():
            raise FileNotFoundError(f"Missing release directory: {local_dir}")
        n_files = sum(1 for p in local_dir.rglob("*") if p.is_file())
        tot_mb = sum(p.stat().st_size for p in local_dir.rglob("*") if p.is_file()) / (1024.0 ** 2)
        print(f"[plan] {repo_type:7s} {repo_id:38s} <- {local_dir.name} ({n_files} files, {tot_mb:.1f} MB, private={is_private})")

    print(f"[plan] collection '{COLLECTION_TITLE}' under '{COLLECTION_NAMESPACE}' (private={is_private}) with {len(COLLECTION_ITEMS)} items")
    if args.dry_run:
        print("[dry-run] All local release packages verified. Exiting without network calls.")
        return

    token = os.environ.get("huggingface_token") or os.environ.get("HF_TOKEN")
    if not token:
        print("ERROR: missing huggingface_token / HF_TOKEN in environment. Run via with-secret huggingface_token -- ...", file=sys.stderr)
        sys.exit(2)

    from huggingface_hub import HfApi

    api = HfApi(token=token)
    if not args.collection_only:
        for repo_id, repo_type, local_dir, commit_msg in selected_targets:
            print(f"[upload] ensuring {repo_type} repo {repo_id} (private={is_private})...", flush=True)
            api.create_repo(repo_id=repo_id, repo_type=repo_type, private=is_private, exist_ok=True)
            print(f"[upload] uploading {local_dir.name} -> {repo_id}...", flush=True)
            api.upload_folder(
                repo_id=repo_id,
                repo_type=repo_type,
                folder_path=str(local_dir),
                commit_message=commit_msg,
                ignore_patterns=["__pycache__/*", "*.pyc", ".DS_Store"],
            )
            print(f"[upload] DONE {repo_id}", flush=True)

    print(f"[collection] creating/updating '{COLLECTION_TITLE}' in namespace '{COLLECTION_NAMESPACE}'...", flush=True)
    col = api.create_collection(
        title=COLLECTION_TITLE,
        namespace=COLLECTION_NAMESPACE,
        description=COLLECTION_DESC,
        private=is_private,
        exists_ok=True,
    )
    for item_id, item_type, note in COLLECTION_ITEMS:
        api.add_collection_item(
            collection_slug=col.slug,
            item_id=item_id,
            item_type=item_type,
            note=note,
            exists_ok=True,
        )
        print(f"[collection] linked {item_type:7s} {item_id}", flush=True)

    print(f"[done] Collection URL: {col.url}", flush=True)


if __name__ == "__main__":
    main()
