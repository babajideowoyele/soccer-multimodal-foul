"""
Shared data loading and label parsing for MVFoul dataset.
"""

import os
import json
import cv2
import torch
import numpy as np


ACTION_MAP = {
    'Tackling': 0, 'Standing tackling': 1, 'High leg': 2,
    'Holding': 3, 'Pushing': 4, 'Elbowing': 5,
    'Challenge': 6, 'Dive': 7,
}

# Severity uses the raw annotation strings: "1.0", "3.0", "5.0"
# Mapping: No offence → 0, Offence+No card → 1, Yellow → 2, Red → 3
SEVERITY_MAP = {
    ('No offence', ''): 0,
    ('No Offence', ''): 0,
    ('Offence', '1.0'): 1,
    ('Offence', '3.0'): 2,
    ('Offence', '5.0'): 3,
}

# Samples to skip (matches VARS data_loader.py filtering)
SKIP_ACTIONS = {'', 'Dont know'}
SKIP_OFFENCE = {'', 'Between'}
SKIP_SEVERITY = {'', '2.0', '4.0'}  # borderline cases


def should_skip(action_dict: dict) -> bool:
    """Return True if this sample should be excluded (ambiguous/borderline)."""
    action_class = action_dict.get('Action class', '')
    offence = action_dict.get('Offence', '')
    severity = action_dict.get('Severity', '')

    if action_class in SKIP_ACTIONS:
        return True
    if offence in SKIP_OFFENCE and action_class != 'Dive':
        return True
    if severity in SKIP_SEVERITY and action_class != 'Dive' and offence not in ('No offence', 'No Offence'):
        return True
    return False


def parse_label(action_dict: dict) -> dict:
    """Parse MVFoul annotation dict into integer labels.

    Applies the same borderline remapping as VARS data_loader.py:
    - Offence=''/Between → treated as 'Offence' (for Dive)
    - Severity=''/2.0/4.0 → treated as '1.0' (No card)
    """
    action_class = action_dict.get('Action class', '')
    action_label = ACTION_MAP.get(action_class, 0)

    offence = action_dict.get('Offence', 'No offence')
    severity = action_dict.get('Severity', '')

    # Remap borderline cases (mirrors VARS data_loader.py lines 60-64)
    if offence in ('', 'Between'):
        offence = 'Offence'
    if severity in ('', '2.0', '4.0'):
        severity = '1.0'

    severity_label = SEVERITY_MAP.get((offence, severity), 0)
    return {'action': action_label, 'severity': severity_label}


def load_annotations(data_root: str, split: str) -> dict:
    """Load MVFoul annotations for a split."""
    ann_path = os.path.join(data_root, split, 'annotations.json')
    with open(ann_path) as f:
        return json.load(f)


def load_video_frames(
    video_path: str,
    num_frames: int = 16,
    image_size: int = 224,
    normalize: bool = False,
    mean: tuple = (123.675, 116.280, 103.530),
    std: tuple = (58.395, 57.120, 57.375),
) -> torch.Tensor:
    """
    Load and preprocess video frames.

    Returns:
        Tensor of shape (T, 3, H, W), float32.
        If normalize=True, applies ImageNet-style normalization.
        Otherwise returns [0, 255] range.
    """
    vid = cv2.VideoCapture(video_path)
    total_frames = int(vid.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        vid.release()
        return None

    indices = torch.linspace(0, total_frames - 1, steps=num_frames).long()
    frames = []

    for idx in indices:
        vid.set(cv2.CAP_PROP_POS_FRAMES, idx.item())
        success, frame = vid.read()
        if success:
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame_rgb = cv2.resize(frame_rgb, (image_size, image_size))
            tensor = torch.from_numpy(frame_rgb).permute(2, 0, 1).float()
            frames.append(tensor)

    vid.release()

    if not frames:
        return None

    while len(frames) < num_frames:
        frames.append(frames[-1])

    video = torch.stack(frames[:num_frames])  # (T, 3, H, W)

    if normalize:
        m = torch.tensor(mean).view(1, 3, 1, 1)
        s = torch.tensor(std).view(1, 3, 1, 1)
        video = (video - m) / s

    return video


def get_clip_views(data_root: str, split: str, action_idx: int,
                   max_views: int = 4) -> list:
    """Get list of video file paths for a clip's views."""
    action_dir = os.path.join(data_root, split, f'action_{action_idx}')
    if not os.path.isdir(action_dir):
        return []

    video_files = sorted([
        f for f in os.listdir(action_dir)
        if f.endswith(('.mp4', '.avi', '.mkv'))
    ])
    return [os.path.join(action_dir, vf) for vf in video_files[:max_views]]
