#!/usr/bin/env bash
# vast/remote_embed.sh — runs ON the rented instance. Meta's dl.fbaipublicfiles.com
# TLS cert expired 2026-11-11, so the normal fair-esm weight download fails. We fetch
# the two .pt files with verification bypassed FOR THAT FETCH ONLY, into torch's hub
# cache; authenticity is then proven back on tin by reproducing a known-good wave3
# embedding (see vast verification step). Then run the fit-#3 probe. No secrets.
set -euo pipefail
cd /root/plm_gen

echo "[remote] installing python deps $(date)"
pip -q install --no-input fair-esm scikit-learn numpy 2>&1 | tail -3 || true

echo "[remote] staging ESM2 weights into torch hub cache (cert bypassed for this fetch only) $(date)"
python - <<'PY'
import os, ssl, urllib.request, torch
ckpt = os.path.join(torch.hub.get_dir(), "checkpoints")
os.makedirs(ckpt, exist_ok=True)
base = "https://dl.fbaipublicfiles.com/fair-esm"
files = {
    f"{base}/models/esm2_t33_650M_UR50D.pt": "esm2_t33_650M_UR50D.pt",
    f"{base}/regression/esm2_t33_650M_UR50D-contact-regression.pt": "esm2_t33_650M_UR50D-contact-regression.pt",
}
ctx = ssl.create_default_context(); ctx.check_hostname = False; ctx.verify_mode = ssl.CERT_NONE
for url, name in files.items():
    dst = os.path.join(ckpt, name)
    if os.path.exists(dst) and os.path.getsize(dst) > 10000:
        print("[remote]   cached:", name); continue
    print("[remote]   downloading:", name)
    with urllib.request.urlopen(url, context=ctx, timeout=180) as r, open(dst, "wb") as f:
        while True:
            b = r.read(1 << 20)
            if not b: break
            f.write(b)
    print("[remote]   saved %d bytes -> %s" % (os.path.getsize(dst), dst))
PY

python - <<'PY'
import torch
print("[remote] cuda?", torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
PY

echo "[remote] running fit #3 probe (round2 -> wave3) $(date)"
python -u round2/esm2_probe.py \
  --synthetic-dir sequences_round2 \
  --eval-dir sequences_wave3 \
  --natural round2/natural_strata_combined.fasta \
  --batch-size 64 \
  --out sequences_wave3/esm2_transfer_from_round2.txt

echo "[remote] DONE $(date). round2 caches:"
ls -la sequences_round2/.emb_cache/ | tail -12
