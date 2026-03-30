# Soccer Multimodal Foul Recognition

Hybrid feature extraction pipeline combining [4M-21](https://github.com/apple/ml-4m) (Apple, NeurIPS 2024) and [VidEoMT](https://github.com/tue-mps/videomt) (TU/e, CVPR 2026) for foul recognition on [SoccerNet MVFoul](https://www.soccer-net.org/).

## The Idea

Current foul recognition approaches encode video clips with a single backbone (e.g. TAdaFormer) that produces one global feature per frame. We decompose this into two complementary capabilities:

- **4M-21** provides a **rich multimodal decomposition** of each frame — DINOv2 features, CLIP features, human poses, depth, segmentation — from a single RGB input. This captures *what is in the frame* across multiple representational axes.

- **VidEoMT** provides **temporal object-level reasoning** via learned queries that propagate across frames. Each query tracks a distinct entity (player) through time. This captures *who does what to whom over time*.

The hybrid pipeline uses 4M-21 to produce per-frame multi-modal tokens, then feeds those tokens into VidEoMT's segmenter blocks where learned queries attend to them and propagate across frames and views.

```
MVFoul clip (V views × T frames × 3 × H × W)
        │
        ▼
┌───────────────────────────────────────────────┐
│  4M-21 XL Encoder (frozen)                    │
│  RGB → cross-modal encoder features           │
│  Output: (B, N_tokens, 2048) per frame        │
│                                               │
│  OR: decoded DINOv2/CLIP/pose tokens          │
└───────────────────────────────────────────────┘
        │
        ▼  per-frame features
┌───────────────────────────────────────────────┐
│  VidEoMT Segmenter Blocks (frozen or tuned)   │
│                                               │
│  200 learned queries attend to frame tokens    │
│  Queries propagate: frame→frame, view→view    │
│                                               │
│  Output: (200, 1024) query embeddings         │
│  with temporal + cross-view context           │
└───────────────────────────────────────────────┘
        │
        ▼
┌───────────────────────────────────────────────┐
│  Foul Classifier (trainable, ~3M params)      │
│  Query attention pooling → view aggregation    │
│  head_action  → 8 foul types                  │
│  head_severity → 4 severity levels             │
└───────────────────────────────────────────────┘
```

## Extraction Strategies

| ID | Frame encoder | Temporal model | Description |
|----|--------------|----------------|-------------|
| **A** | 4M-21 encoder | Mean-pool | Fast baseline: pooled cross-modal features, no temporal reasoning |
| **B** | 4M-21 multi-modal | Mean-pool | Ablation: which modalities matter for fouls? |
| **C** | VidEoMT queries | Per-view propagation | Object-level temporal features, views processed independently |
| **D** | VidEoMT queries | Cross-view propagation | Queries carry memory across views (novel) |
| **E** | 4M-21 encoder → VidEoMT queries | Cross-view propagation | **Hybrid**: 4M-21 frame tokens fed into VidEoMT segmenter |

## Setup

```bash
git clone https://github.com/<your-org>/soccer-multimodal-foul.git
cd soccer-multimodal-foul

# Install 4M-21
pip install git+https://github.com/apple/ml-4m.git

# Install VidEoMT dependencies
pip install git+https://github.com/facebookresearch/detectron2.git --no-build-isolation
pip install git+https://github.com/cocodataset/panopticapi.git

# Clone VidEoMT (for model code — not pip-installable)
git clone https://github.com/tue-mps/videomt.git deps/videomt

# Install remaining deps
pip install -r requirements.txt
```

Download VidEoMT OVIS checkpoint:
```bash
mkdir -p checkpoints
wget https://huggingface.co/tue-mps/VidEoMT/resolve/main/ovis_vit_large_52.5.pth \
  -O checkpoints/videomt_ovis_l.pth
```

## Quick Start

```bash
# Strategy A: 4M-21 encoder features (fastest)
python scripts/extract_4m21_features.py \
  --data-root /path/to/mvfouls --output-dir features/4m21_encoder --strategy encoder

# Strategy C: VidEoMT query features (per-view temporal)
python scripts/extract_videomt_features.py \
  --data-root /path/to/mvfouls --output-dir features/videomt_perview \
  --checkpoint checkpoints/videomt_ovis_l.pth --cross-view false

# Strategy D: VidEoMT cross-view queries (novel)
python scripts/extract_videomt_features.py \
  --data-root /path/to/mvfouls --output-dir features/videomt_crossview \
  --checkpoint checkpoints/videomt_ovis_l.pth --cross-view true

# Strategy E: Hybrid (4M-21 tokens → VidEoMT queries)
python scripts/extract_hybrid_features.py \
  --data-root /path/to/mvfouls --output-dir features/hybrid \
  --checkpoint checkpoints/videomt_ovis_l.pth

# Train classifier on any extracted features
python scripts/train_classifier.py \
  --feature-dir features/videomt_crossview --data-root /path/to/mvfouls

# Run full comparison
bash scripts/run_all.sh /path/to/mvfouls
```

## Expected Results

| Strategy | Frame encoder | Temporal | BA_action | BA_severity | Combined |
|----------|-------------|----------|-----------|-------------|----------|
| Baseline | TAdaFormer-L/14 | Adaptive conv | ? | ? | ~35.8 |
| A | 4M-21 encoder | Mean-pool | ? | ? | ? |
| B | 4M-21 multi-modal | Mean-pool | ? | ? | ? |
| C | VidEoMT queries | Per-view | ? | ? | ? |
| D | VidEoMT queries | Cross-view | ? | ? | ? |
| **E** | **4M-21 → VidEoMT** | **Cross-view** | ? | ? | ? |

## License

Code: MIT. Model weights: see [4M-21 license](https://github.com/apple/ml-4m/blob/main/LICENSE_WEIGHTS) and [VidEoMT license](https://github.com/tue-mps/videomt/blob/main/LICENSE).
