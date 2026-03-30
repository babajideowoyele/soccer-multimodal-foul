"""
Extract VidEoMT query features from MVFoul clips.

Strategy C (--cross-view false): Per-view query propagation, views processed independently.
Strategy D (--cross-view true): Cross-view query propagation (novel).
"""

import os
import sys
import argparse

import torch
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.videomt_extractor import load_videomt, extract_queries_per_view, extract_queries_cross_view
from models.data_utils import load_annotations, get_clip_views, load_video_frames

# DINOv2 normalization (VidEoMT uses DINOv2 backbone)
DINOV2_MEAN = (123.675, 116.280, 103.530)
DINOV2_STD = (58.395, 57.120, 57.375)


def extract_clip(videomt_model, view_paths, num_frames, cross_view, device):
    """Extract VidEoMT features for one clip."""
    views = []
    for vpath in view_paths:
        frames = load_video_frames(
            vpath, num_frames=num_frames, image_size=640,
            normalize=True, mean=DINOV2_MEAN, std=DINOV2_STD,
        )
        if frames is not None:
            views.append(frames)

    if not views:
        return None

    if cross_view:
        final_queries, per_view = extract_queries_cross_view(videomt_model, views, device)
        # Pool per-view: take last frame's queries
        num_q, D = final_queries.shape
        padded = torch.zeros(4, num_q, D)
        for v_idx, vq in enumerate(per_view):
            padded[v_idx] = vq[-1]  # Last frame queries

        return {
            'per_view_queries': padded,
            'cross_view_queries': final_queries,
            'per_view_pooled': padded.mean(dim=1),
            'cross_view_pooled': final_queries.mean(dim=0),
            'num_views': len(views),
        }
    else:
        per_view = []
        for view_frames in views:
            queries = extract_queries_per_view(videomt_model, view_frames, device)
            per_view.append(queries[-1])  # Last frame queries: (num_q, D)

        num_q, D = per_view[0].shape
        padded = torch.zeros(4, num_q, D)
        for v_idx, vq in enumerate(per_view):
            padded[v_idx] = vq

        return {
            'per_view_queries': padded,
            'per_view_pooled': padded.mean(dim=1),
            'num_views': len(views),
        }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-root', required=True)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--checkpoint', default='checkpoints/videomt_ovis_l.pth')
    parser.add_argument('--videomt-repo', default='deps/videomt')
    parser.add_argument('--cross-view', type=lambda x: x.lower() == 'true', default=False)
    parser.add_argument('--num-frames', type=int, default=16)
    parser.add_argument('--splits', nargs='+', default=['train', 'val', 'test'])
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()

    model = load_videomt(args.checkpoint, args.videomt_repo, args.device)

    for split in args.splits:
        annotations = load_annotations(args.data_root, split)
        num_actions = annotations.get('Number of actions', len(annotations.get('Actions', {})))
        out_dir = os.path.join(args.output_dir, split)
        os.makedirs(out_dir, exist_ok=True)

        for action_idx in tqdm(range(num_actions), desc=f'{split}'):
            view_paths = get_clip_views(args.data_root, split, action_idx)
            if not view_paths:
                continue

            result = extract_clip(model, view_paths, args.num_frames, args.cross_view, args.device)
            if result is not None:
                result['action_idx'] = action_idx
                torch.save(result, os.path.join(out_dir, f'action_{action_idx}.pt'))

        print(f'Done: {split}')


if __name__ == '__main__':
    main()
