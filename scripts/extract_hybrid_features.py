"""
Strategy E: Hybrid 4M-21 → VidEoMT feature extraction.

1. Encode each frame with 4M-21 encoder → rich cross-modal tokens
2. Feed those tokens into VidEoMT's segmenter blocks as patch inputs
3. VidEoMT queries attend to 4M tokens and propagate across frames/views

This combines 4M-21's multi-modal frame understanding with VidEoMT's
temporal object tracking — the queries learn "which 4M features belong
to which player" and track them over time.
"""

import os
import sys
import json
import argparse

import cv2
import torch
import numpy as np
from tqdm import tqdm

# Add parent to path for model imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.fourm_extractor import load_4m21, extract_encoder_features
from models.videomt_extractor import load_videomt, extract_hybrid_queries
from models.data_utils import load_annotations, get_clip_views, load_video_frames


def extract_clip_hybrid(
    fourm_model,
    videomt_model,
    view_paths: list,
    num_frames: int = 16,
    device: str = 'cuda',
) -> dict:
    """
    Extract hybrid features for one MVFoul clip.

    Pipeline:
        1. Load frames for each view
        2. Encode all frames with 4M-21 encoder → (T, N_tokens, 2048)
        3. For each view, feed 4M tokens into VidEoMT segmenter with query propagation
        4. Optionally propagate queries across views

    Returns dict with per-view and cross-view query features.
    """
    all_4m_features = []  # Per view: (T, N, 2048)
    valid_views = 0

    # Step 1-2: Extract 4M-21 encoder features per view
    for vpath in view_paths:
        # Normalize with DINOv2 stats for 4M-21
        frames = load_video_frames(vpath, num_frames=num_frames, image_size=224, normalize=True)
        if frames is None:
            continue

        # Batch encode all frames
        _, tokens = extract_encoder_features(fourm_model, frames, device=device)
        all_4m_features.append(tokens)  # (T, N, 2048)
        valid_views += 1

    if valid_views == 0:
        return None

    # Step 3: Per-view VidEoMT query extraction from 4M tokens
    # Each call to extract_hybrid_queries clears memory, so views are independent
    per_view_queries = []
    for view_tokens in all_4m_features:
        queries = extract_hybrid_queries(videomt_model, view_tokens, device=device)
        per_view_queries.append(queries)  # (num_q, D)

    # Step 4: Cross-view — process all views sequentially WITHOUT clearing memory
    videomt_model._clear_memory()  # Clear once before all views
    for view_tokens in all_4m_features:
        # Manual inline of extract_hybrid_queries WITHOUT _clear_memory()
        D_videomt = videomt_model.embed_dim
        T, N, D_4m = view_tokens.shape
        proj = view_tokens[:, :, :D_videomt] if D_4m != D_videomt else view_tokens

        for t in range(T):
            x = proj[t:t + 1].to(device)
            q_input = (
                videomt_model.q.weight[None, :, :]
                if videomt_model.last_query_embed is None
                else videomt_model.last_query_embed
            )
            x_frame = torch.cat([q_input, x], dim=1)
            for block in videomt_model.encoder.backbone.blocks[
                videomt_model.segmenter_blocks[0]:videomt_model.segmenter_blocks[-1] + 1
            ]:
                x_frame = x_frame + block.drop_path1(
                    block.ls1(videomt_model._attn(block.attn, block.norm1(x_frame), None))
                )
                x_frame = x_frame + block.drop_path2(
                    block.ls2(block.mlp(block.norm2(x_frame)))
                )
            propag_query = videomt_model.query_updater(x_frame[:, :videomt_model.num_q, :])
            videomt_model.last_query_embed = propag_query + videomt_model.q.weight[None, :, :]

    # Final queries encode all views
    normed = videomt_model.encoder.backbone.norm(x_frame)
    cross_view_queries = normed[:, :videomt_model.num_q, :].squeeze(0).cpu()

    # Pad to 4 views
    num_q, D = per_view_queries[0].shape
    padded_per_view = torch.zeros(4, num_q, D)
    for v_idx, vq in enumerate(per_view_queries):
        padded_per_view[v_idx] = vq

    return {
        'per_view_queries': padded_per_view,        # (4, 200, 1024) — per-view
        'cross_view_queries': cross_view_queries,    # (200, 1024) — cross-view
        'per_view_pooled': padded_per_view.mean(dim=1),  # (4, 1024) — mean over queries
        'cross_view_pooled': cross_view_queries.mean(dim=0),  # (1024,)
        'num_views': valid_views,
    }


def extract_dataset(
    fourm_model,
    videomt_model,
    data_root: str,
    split: str,
    output_dir: str,
    num_frames: int = 16,
    device: str = 'cuda',
):
    """Extract hybrid features for entire MVFoul split."""
    annotations = load_annotations(data_root, split)
    os.makedirs(output_dir, exist_ok=True)

    num_actions = annotations.get('Number of actions', len(annotations.get('Actions', {})))

    for action_idx in tqdm(range(num_actions), desc=f'{split}'):
        view_paths = get_clip_views(data_root, split, action_idx)
        if not view_paths:
            continue

        result = extract_clip_hybrid(
            fourm_model, videomt_model, view_paths,
            num_frames=num_frames, device=device,
        )
        if result is None:
            continue

        result['action_idx'] = action_idx
        torch.save(result, os.path.join(output_dir, f'action_{action_idx}.pt'))


def main():
    parser = argparse.ArgumentParser(description='Hybrid 4M-21 + VidEoMT extraction')
    parser.add_argument('--data-root', required=True)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--fourm-model', default='EPFL-VILAB/4M-21_XL')
    parser.add_argument('--videomt-checkpoint', default='checkpoints/videomt_ovis_l.pth')
    parser.add_argument('--videomt-repo', default='deps/videomt')
    parser.add_argument('--num-frames', type=int, default=16)
    parser.add_argument('--splits', nargs='+', default=['train', 'val', 'test'])
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()

    fourm_model, _ = load_4m21(args.fourm_model, args.device)
    videomt_model = load_videomt(
        args.videomt_checkpoint,
        videomt_repo=args.videomt_repo,
        device=args.device,
    )

    for split in args.splits:
        extract_dataset(
            fourm_model, videomt_model,
            args.data_root, split,
            os.path.join(args.output_dir, split),
            num_frames=args.num_frames,
            device=args.device,
        )
        print(f'Done: {split}')


if __name__ == '__main__':
    main()
