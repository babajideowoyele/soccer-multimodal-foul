"""
Extract 4M-21 features from MVFoul clips.

Strategy A (--strategy encoder): Fast encoder features, 2048-dim per frame.
Strategy B (--strategy multimodal): Decoded modality tokens (DINOv2, CLIP, poses).
"""

import os
import sys
import argparse

import cv2
import torch
import numpy as np
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.fourm_extractor import load_4m21, extract_encoder_features, extract_multimodal_tokens, prepare_rgb
from models.data_utils import load_annotations, get_clip_views, load_video_frames


def extract_encoder(fourm_model, view_paths, num_frames, batch_size, device):
    """Strategy A: encoder features."""
    view_features = []
    for vpath in view_paths:
        frames = load_video_frames(vpath, num_frames=num_frames, image_size=224, normalize=True)
        if frames is None:
            continue
        all_pooled = []
        for i in range(0, frames.shape[0], batch_size):
            batch = frames[i:i + batch_size]
            pooled, _ = extract_encoder_features(fourm_model, batch, device=device)
            all_pooled.append(pooled)
        view_features.append(torch.cat(all_pooled, dim=0))

    if not view_features:
        return None

    D = view_features[0].shape[-1]
    padded = torch.zeros(4, num_frames, D)
    for v, vf in enumerate(view_features):
        padded[v, :vf.shape[0]] = vf

    return {
        'encoder_features': padded,
        'encoder_pooled': padded.mean(dim=1),
        'num_views': len(view_features),
    }


def extract_multimodal(fourm_sampler, view_paths, num_frames, modalities, device):
    """Strategy B: decoded multi-modal tokens."""
    all_view_mods = {m: [] for m in modalities}
    num_views = 0

    for vpath in view_paths:
        frames = load_video_frames(vpath, num_frames=num_frames, image_size=224)
        if frames is None:
            continue

        frame_mods = {m: [] for m in modalities}
        for t in range(frames.shape[0]):
            frame_np = frames[t].permute(1, 2, 0).numpy().astype(np.uint8)
            rgb_tensor = prepare_rgb(frame_np)
            result = extract_multimodal_tokens(fourm_sampler, rgb_tensor, modalities, device)
            for m in modalities:
                if m in result:
                    frame_mods[m].append(result[m].squeeze(0))

        for m in modalities:
            if frame_mods[m]:
                all_view_mods[m].append(torch.stack(frame_mods[m]))
        num_views += 1

    if num_views == 0:
        return None

    save_dict = {'num_views': num_views}
    for m in modalities:
        if all_view_mods[m]:
            sample = all_view_mods[m][0]
            padded = torch.zeros(4, *sample.shape)
            for v, vf in enumerate(all_view_mods[m]):
                padded[v] = vf
            save_dict[m] = padded

    return save_dict


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-root', required=True)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--strategy', choices=['encoder', 'multimodal'], default='encoder')
    parser.add_argument('--model', default='EPFL-VILAB/4M-21_XL')
    parser.add_argument('--modalities', nargs='+', default=['tok_dinov2@224', 'tok_clip@224', 'human_poses'])
    parser.add_argument('--num-frames', type=int, default=16)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--splits', nargs='+', default=['train', 'val', 'test'])
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()

    fourm_model, fourm_sampler = load_4m21(args.model, args.device)

    for split in args.splits:
        annotations = load_annotations(args.data_root, split)
        num_actions = annotations.get('Number of actions', len(annotations.get('Actions', {})))
        out_dir = os.path.join(args.output_dir, split)
        os.makedirs(out_dir, exist_ok=True)

        for action_idx in tqdm(range(num_actions), desc=f'{split}'):
            view_paths = get_clip_views(args.data_root, split, action_idx)
            if not view_paths:
                continue

            if args.strategy == 'encoder':
                result = extract_encoder(fourm_model, view_paths, args.num_frames, args.batch_size, args.device)
            else:
                result = extract_multimodal(fourm_sampler, view_paths, args.num_frames, args.modalities, args.device)

            if result is not None:
                result['action_idx'] = action_idx
                torch.save(result, os.path.join(out_dir, f'action_{action_idx}.pt'))

        print(f'Done: {split}')


if __name__ == '__main__':
    main()
