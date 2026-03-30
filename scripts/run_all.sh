#!/bin/bash
# Run all 5 strategies and compare results.
#
# Usage: bash scripts/run_all.sh <data_root> [device]
#
# Prerequisites:
#   pip install git+https://github.com/apple/ml-4m.git
#   git clone https://github.com/tue-mps/videomt.git deps/videomt
#   wget -O checkpoints/videomt_ovis_l.pth https://huggingface.co/tue-mps/VidEoMT/resolve/main/ovis_vit_large_52.5.pth

set -e

DATA_ROOT=${1:?"Usage: $0 <data_root> [device]"}
DEVICE=${2:-cuda}
EPOCHS=100
LR=1e-3

mkdir -p results features

echo "========================================"
echo "Soccer Multimodal Foul Recognition"
echo "Full comparison: 5 strategies"
echo "========================================"
echo ""

# ---- Strategy A: 4M-21 encoder ----
echo ">>> [A] 4M-21 encoder features"
python scripts/extract_4m21_features.py \
  --data-root "$DATA_ROOT" --output-dir features/A_4m21_encoder --strategy encoder --device $DEVICE

python scripts/train_classifier.py \
  --feature-dir features/A_4m21_encoder --data-root "$DATA_ROOT" \
  --epochs $EPOCHS --lr $LR --save-path results/A_4m21_encoder.pth --device $DEVICE \
  2>&1 | tee results/A_log.txt | tail -3
echo ""

# ---- Strategy B: 4M-21 multi-modal ----
echo ">>> [B] 4M-21 multi-modal (DINOv2 + CLIP + poses)"
python scripts/extract_4m21_features.py \
  --data-root "$DATA_ROOT" --output-dir features/B_4m21_multimodal --strategy multimodal --device $DEVICE

python scripts/train_classifier.py \
  --feature-dir features/B_4m21_multimodal --data-root "$DATA_ROOT" \
  --epochs $EPOCHS --lr $LR --save-path results/B_4m21_multimodal.pth --device $DEVICE \
  2>&1 | tee results/B_log.txt | tail -3
echo ""

# ---- Strategy C: VidEoMT per-view ----
echo ">>> [C] VidEoMT per-view queries"
python scripts/extract_videomt_features.py \
  --data-root "$DATA_ROOT" --output-dir features/C_videomt_perview --cross-view false --device $DEVICE

python scripts/train_classifier.py \
  --feature-dir features/C_videomt_perview --data-root "$DATA_ROOT" \
  --epochs $EPOCHS --lr $LR --save-path results/C_videomt_perview.pth --device $DEVICE \
  2>&1 | tee results/C_log.txt | tail -3
echo ""

# ---- Strategy D: VidEoMT cross-view ----
echo ">>> [D] VidEoMT cross-view queries (novel)"
python scripts/extract_videomt_features.py \
  --data-root "$DATA_ROOT" --output-dir features/D_videomt_crossview --cross-view true --device $DEVICE

python scripts/train_classifier.py \
  --feature-dir features/D_videomt_crossview --data-root "$DATA_ROOT" \
  --epochs $EPOCHS --lr $LR --save-path results/D_videomt_crossview.pth --device $DEVICE \
  2>&1 | tee results/D_log.txt | tail -3
echo ""

# ---- Strategy E: Hybrid ----
echo ">>> [E] Hybrid: 4M-21 → VidEoMT (novel)"
python scripts/extract_hybrid_features.py \
  --data-root "$DATA_ROOT" --output-dir features/E_hybrid --device $DEVICE

python scripts/train_classifier.py \
  --feature-dir features/E_hybrid --data-root "$DATA_ROOT" \
  --epochs $EPOCHS --lr $LR --save-path results/E_hybrid.pth --device $DEVICE \
  2>&1 | tee results/E_log.txt | tail -3
echo ""

# ---- Summary ----
echo "========================================"
echo "RESULTS SUMMARY"
echo "========================================"
for LOG in results/*_log.txt; do
  STRATEGY=$(basename "$LOG" .txt | sed 's/_log//')
  BEST=$(grep ' \*' "$LOG" | tail -1)
  echo "$STRATEGY: $BEST"
done
echo "========================================"
