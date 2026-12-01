# vast/v3_head_config.sh — tunables for PerTokenDetector v3 Head-Only Pass:
#   - Clean 188d (L12+L24+L33 + logit2 scalars, 0 x_global, 0 unsigned hidden norms)
#   - Fold-safe 1:1 matched-family natural negatives + additive unbiased decoupled background stratum shares
#   - Template-level eval-parent blocking on naturals (no censoring of unconditional or colliding synthetics)
#   - Co-batched hybrid paired training with safe default w=0.0, m=1.5 (override with --paired-loss-weight 0.05 to test a gentle hinge)
#   - Full 4-stratum aux natural pool (--use-all-aux-nat) + cross-class <25%-ID OOB filter
#   - Head-only Stage A (3-seed OOB-selected ensemble, no QKV/FFN LoRA), 2-Fold CV + 4-Arch Mini-LOAO
# Sourced by v3_head_run.sh and v3_head_teardown.sh. No secrets here.

VAST_MAX_DPH="${VAST_MAX_DPH:-1.95}"          # $/hr ceiling (>=2x 40GB+ A100 / L40S / A6000 Ada)
VAST_MIN_RELIABILITY="0.97"
VAST_MIN_INET_DOWN="500"                      # Mbps
VAST_MIN_GPU_RAM="${VAST_MIN_GPU_RAM:-38}"    # GB per-GPU VRAM
VAST_MIN_CPU_RAM="${VAST_MIN_CPU_RAM:-300}"   # GB host RAM (safe headroom for Waves 2-7.1 L12+L24+L33 caches + 2 workers)
VAST_GPU_NAME_FILTER="${VAST_GPU_NAME_FILTER:-A100}"
VAST_IMAGE="pytorch/pytorch:2.5.1-cuda12.4-cudnn9-devel"
VAST_DISK_GB="200"
VAST_LABEL="plm-v3-head"

# Default v3 head-only pass: Waves 2-7.1 + 188d logit2 + v3 per-cell gradient budgets +
# OOB-carve-before-matched fix + unified v3 W7.1 fold-safe matched-family + additive unbiased decoupled bg +
# co-batched hybrid paired training (w=0.0, m=1.5; no colliding-syn censoring) +
# full aux naturals + Folds 0,1 + 4-Arch Mini-LOAO (Mini-LOAO stays ON).
VAST_DEFAULT_TRAIN_ARGS="--stage-a-only --use-l12 --legacy-scalar-mode logit2 --use-all-aux-nat --oob-carve-before-matched --matched-family-additive-bg --syn-grad-budget-profile v3 --wave7-dir /root/plm_gen/sequences_wave7_filtered --wave71-dir /root/plm_gen/sequences_wave71_filtered --w7-protmamba-keep-manifest /root/plm_gen/round2/w7_protmamba_ql_keep_manifest.tsv --w71-zymctrl-keep-manifest /root/plm_gen/round2/w71_zymctrl_ql_keep_manifest.tsv --w55-train-excl-tsv /root/plm_gen/round2/w55_train_leak_exclusions_v3.tsv --matched-family-pairs-tsv /root/plm_gen/round2/matched_family_pairs_v3_w71.tsv --matched-family-nat-fasta /root/plm_gen/round2/natural_matched_family_v3_w71.fasta --matched-family-bg-mode decoupled --paired-training-mode hybrid --paired-loss-weight 0.0 --paired-margin 1.5 --folds 0,1 --skip-final-prod"

# --- Safety deadlines --------------------------------------------------------
VAST_DEADLINE_MIN="${VAST_DEADLINE_MIN:-210}" # 3.5-hr hard wall-clock cap (auto-bumped to 300m for --all-folds)
VAST_SSH_WAIT_MIN="12"

# --- Paths -------------------------------------------------------------------
PROJECT_DIR="/home/iodide/projects/pangram-bio"
SSH_KEY="${HOME}/.ssh/id_ed25519"
REMOTE_ROOT="/root/plm_gen"

# --- vastai call wrapper -----------------------------------------------------
vastai_json() {
  local out
  out="$(vastai "$@" --raw 2>&1)" || true
  if ! printf '%s' "$out" | python3 -I -c '
import json, sys
raw = sys.stdin.read().strip()
if not raw:
    sys.exit(1)
try:
    d = json.loads(raw)
except Exception:
    sys.exit(1)
if isinstance(d, dict) and (d.get("error") or d.get("success") is False):
    sys.exit(1)
' 2>/dev/null; then
    echo "vastai error on: $*" >&2
    printf '%s\n' "$out" >&2
    return 1
  fi
  printf '%s' "$out"
}
