"""
Generate synthetic MVFoul-like data for server smoke testing.

Creates fake video clips and annotations that match the real dataset
structure exactly, so the full pipeline can be tested end-to-end
without the NDA-gated SoccerNet dataset.

Usage:
    python scripts/generate_synthetic_data.py --output-dir /tmp/mvfoul_synthetic --num-actions 20

This creates:
    /tmp/mvfoul_synthetic/
        train/
            annotations.json
            action_0/clip_0.mp4, clip_1.mp4
            action_1/clip_0.mp4, clip_1.mp4, clip_2.mp4
            ...
        val/
            annotations.json
            action_0/clip_0.mp4, ...
"""

import os
import json
import argparse
import numpy as np

try:
    import cv2
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False


ACTION_CLASSES = [
    'Tackling', 'Standing tackling', 'High leg', 'Holding',
    'Pushing', 'Elbowing', 'Challenge', 'Dive',
]

OFFENCE_SEVERITY = [
    ('No offence', ''),
    ('Offence', '1.0'),
    ('Offence', '3.0'),
    ('Offence', '5.0'),
]

# Also include some borderline cases to test filtering
BORDERLINE_CASES = [
    ('Between', '2.0'),
    ('Offence', '4.0'),
    ('', ''),
]


def generate_synthetic_video(path, num_frames=125, height=224, width=224, fps=25):
    """Create a synthetic video with random coloured frames."""
    if not HAS_CV2:
        # Fallback: create a tiny dummy file
        with open(path, 'wb') as f:
            f.write(b'\x00' * 1024)
        return

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(path, fourcc, fps, (width, height))

    for i in range(num_frames):
        # Generate frames with some temporal variation (colour gradient)
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        frame[:, :, 0] = int(255 * i / num_frames)  # Blue channel varies
        frame[:, :, 1] = np.random.randint(50, 200)  # Green random
        frame[:, :, 2] = 128  # Red constant

        # Add a moving circle to simulate a "ball"
        cx = int(width * 0.3 + width * 0.4 * i / num_frames)
        cy = int(height * 0.5 + height * 0.2 * np.sin(2 * np.pi * i / num_frames))
        cv2.circle(frame, (cx, cy), 10, (255, 255, 255), -1)

        writer.write(frame)

    writer.release()


def generate_split(output_dir, split, num_actions, rng):
    """Generate one split (train/val/test) with annotations and videos."""
    split_dir = os.path.join(output_dir, split)
    os.makedirs(split_dir, exist_ok=True)

    annotations = {'Actions': {}}

    for i in range(num_actions):
        action_dir = os.path.join(split_dir, f'action_{i}')
        os.makedirs(action_dir, exist_ok=True)

        # 2-4 views per action
        num_views = rng.integers(2, 5)
        for v in range(num_views):
            video_path = os.path.join(action_dir, f'clip_{v}.mp4')
            generate_synthetic_video(video_path)

        # Random labels
        action_class = rng.choice(ACTION_CLASSES)

        # 80% valid labels, 20% borderline (to test filtering)
        if rng.random() < 0.8:
            offence, severity = OFFENCE_SEVERITY[rng.integers(0, len(OFFENCE_SEVERITY))]
        else:
            offence, severity = BORDERLINE_CASES[rng.integers(0, len(BORDERLINE_CASES))]

        # Occasionally use 'Dont know' action (should be filtered)
        if rng.random() < 0.05:
            action_class = 'Dont know'

        annotations['Actions'][str(i)] = {
            'Action class': action_class,
            'Offence': offence,
            'Severity': severity,
            'Clips': [f'clip_{v}.mp4' for v in range(num_views)],
        }

    annotations['Number of actions'] = num_actions

    ann_path = os.path.join(split_dir, 'annotations.json')
    with open(ann_path, 'w') as f:
        json.dump(annotations, f, indent=2)

    print(f'  {split}: {num_actions} actions, {sum(1 for a in annotations["Actions"].values() if a["Action class"] != "Dont know" and a["Offence"] not in ("", "Between"))} valid')


def main():
    parser = argparse.ArgumentParser(description='Generate synthetic MVFoul data')
    parser.add_argument('--output-dir', default='/tmp/mvfoul_synthetic')
    parser.add_argument('--num-actions', type=int, default=20,
                        help='Actions per split (default 20, real dataset has ~2900 train)')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)

    print(f'Generating synthetic MVFoul data at {args.output_dir}')
    generate_split(args.output_dir, 'train', args.num_actions, rng)
    generate_split(args.output_dir, 'val', max(args.num_actions // 4, 4), rng)
    generate_split(args.output_dir, 'test', max(args.num_actions // 4, 4), rng)

    print(f'\nDone. Test the pipeline with:')
    print(f'  python scripts/extract_4m21_features.py --data-root {args.output_dir} --output-dir /tmp/features_test --strategy encoder --num-frames 4')
    print(f'  python scripts/train_classifier.py --feature-dir /tmp/features_test --data-root {args.output_dir} --epochs 5')


if __name__ == '__main__':
    main()
