"""
Full pipeline smoke test using synthetic data.
Does NOT require GPU, 4M-21, or VidEoMT.

Tests the complete flow: generate data → create fake features → train classifier → evaluate.
This verifies the entire pipeline works before spending GPU hours on real extraction.

Usage:
    python scripts/smoke_test.py
"""

import os
import sys
import json
import tempfile
import shutil

import torch
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.data_utils import ACTION_MAP, SEVERITY_MAP, should_skip, parse_label


def create_synthetic_dataset(root, num_train=16, num_val=4):
    """Create minimal synthetic dataset with annotations."""
    rng = np.random.default_rng(42)

    actions = list(ACTION_MAP.keys())
    severities = [('No offence', ''), ('Offence', '1.0'), ('Offence', '3.0'), ('Offence', '5.0')]

    for split, n in [('train', num_train), ('val', num_val)]:
        split_dir = os.path.join(root, split)
        os.makedirs(split_dir, exist_ok=True)
        ann = {'Actions': {}, 'Number of actions': n}

        for i in range(n):
            action_dir = os.path.join(split_dir, f'action_{i}')
            os.makedirs(action_dir, exist_ok=True)

            action_class = actions[rng.integers(0, len(actions))]
            offence, severity = severities[rng.integers(0, len(severities))]

            ann['Actions'][str(i)] = {
                'Action class': action_class,
                'Offence': offence,
                'Severity': severity,
            }

        with open(os.path.join(split_dir, 'annotations.json'), 'w') as f:
            json.dump(ann, f)

    return root


def create_fake_pooled_features(data_root, feature_dir, dim=2048):
    """Create fake pooled features (.pt files) matching the pipeline output format."""
    for split in ['train', 'val']:
        ann_path = os.path.join(data_root, split, 'annotations.json')
        with open(ann_path) as f:
            ann = json.load(f)

        feat_split = os.path.join(feature_dir, split)
        os.makedirs(feat_split, exist_ok=True)

        for idx_str in ann['Actions']:
            idx = int(idx_str)
            data = {
                'encoder_pooled': torch.randn(4, dim),  # 4 views, D dims
                'num_views': 4,
                'action_idx': idx,
            }
            torch.save(data, os.path.join(feat_split, f'action_{idx}.pt'))


def create_fake_query_features(data_root, feature_dir, dim=1024, num_queries=200):
    """Create fake query features (.pt files) matching VidEoMT output."""
    for split in ['train', 'val']:
        ann_path = os.path.join(data_root, split, 'annotations.json')
        with open(ann_path) as f:
            ann = json.load(f)

        feat_split = os.path.join(feature_dir, split)
        os.makedirs(feat_split, exist_ok=True)

        for idx_str in ann['Actions']:
            idx = int(idx_str)
            data = {
                'per_view_queries': torch.randn(4, num_queries, dim),
                'per_view_pooled': torch.randn(4, dim),
                'num_views': 4,
                'action_idx': idx,
            }
            torch.save(data, os.path.join(feat_split, f'action_{idx}.pt'))


def run_smoke_test():
    print('=' * 60)
    print('SMOKE TEST: soccer-multimodal-foul pipeline')
    print('=' * 60)

    tmpdir = tempfile.mkdtemp(prefix='smf_smoke_')
    data_root = os.path.join(tmpdir, 'data')
    errors = []

    try:
        # Step 1: Create synthetic dataset
        print('\n[1/5] Creating synthetic dataset...')
        create_synthetic_dataset(data_root, num_train=16, num_val=4)
        for split in ['train', 'val']:
            ann_path = os.path.join(data_root, split, 'annotations.json')
            assert os.path.exists(ann_path), f'Missing {ann_path}'
        print('  OK: annotations created for train + val')

        # Step 2: Verify label parsing
        print('\n[2/5] Verifying label parsing...')
        with open(os.path.join(data_root, 'train', 'annotations.json')) as f:
            ann = json.load(f)
        parsed = 0
        skipped = 0
        for idx_str, action in ann['Actions'].items():
            if should_skip(action):
                skipped += 1
                continue
            labels = parse_label(action)
            assert 0 <= labels['action'] <= 7, f'Action label out of range: {labels["action"]}'
            assert 0 <= labels['severity'] <= 3, f'Severity label out of range: {labels["severity"]}'
            parsed += 1
        print(f'  OK: {parsed} parsed, {skipped} skipped')

        # Step 3: Test pooled classifier (Strategy A/B)
        print('\n[3/5] Testing pooled classifier (Strategy A)...')
        feat_dir_pooled = os.path.join(tmpdir, 'features_pooled')
        create_fake_pooled_features(data_root, feat_dir_pooled, dim=2048)

        from scripts.train_classifier import FoulDataset, PooledClassifier, train_epoch, evaluate, compute_class_weights
        from torch.utils.data import DataLoader

        train_ds = FoulDataset(os.path.join(feat_dir_pooled, 'train'), data_root, 'train')
        val_ds = FoulDataset(os.path.join(feat_dir_pooled, 'val'), data_root, 'val')
        assert len(train_ds) > 0, 'No training samples loaded'

        train_loader = DataLoader(train_ds, batch_size=4, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=4)

        model = PooledClassifier(feat_dim=2048)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        wa = compute_class_weights(train_ds, 'action')
        ws = compute_class_weights(train_ds, 'severity')

        loss = train_epoch(model, train_loader, opt, 'cpu', wa, ws)
        assert not np.isnan(loss), f'NaN loss on first epoch'
        metrics = evaluate(model, val_loader, 'cpu')
        print(f'  OK: loss={loss:.4f}, BA_action={metrics["ba_action"]:.4f}, BA_severity={metrics["ba_severity"]:.4f}')

        # Step 4: Test query classifier (Strategy C/D)
        print('\n[4/5] Testing query classifier (Strategy C)...')
        feat_dir_queries = os.path.join(tmpdir, 'features_queries')
        create_fake_query_features(data_root, feat_dir_queries, dim=1024, num_queries=200)

        from scripts.train_classifier import QueryClassifier, detect_feature_format

        fmt, dim, nq = detect_feature_format(os.path.join(feat_dir_queries, 'train'))
        assert fmt == 'queries', f'Expected queries format, got {fmt}'
        assert dim == 1024, f'Expected dim=1024, got {dim}'
        assert nq == 200, f'Expected 200 queries, got {nq}'

        train_ds_q = FoulDataset(os.path.join(feat_dir_queries, 'train'), data_root, 'train')
        val_ds_q = FoulDataset(os.path.join(feat_dir_queries, 'val'), data_root, 'val')
        train_loader_q = DataLoader(train_ds_q, batch_size=4, shuffle=True)
        val_loader_q = DataLoader(val_ds_q, batch_size=4)

        model_q = QueryClassifier(embed_dim=1024, num_queries=200)
        opt_q = torch.optim.AdamW(model_q.parameters(), lr=1e-3)
        wa_q = compute_class_weights(train_ds_q, 'action')
        ws_q = compute_class_weights(train_ds_q, 'severity')

        loss_q = train_epoch(model_q, train_loader_q, opt_q, 'cpu', wa_q, ws_q)
        assert not np.isnan(loss_q), f'NaN loss on query classifier'
        metrics_q = evaluate(model_q, val_loader_q, 'cpu')
        print(f'  OK: loss={loss_q:.4f}, BA_action={metrics_q["ba_action"]:.4f}, BA_severity={metrics_q["ba_severity"]:.4f}')

        # Step 5: Multi-epoch training (check no crashes over time)
        print('\n[5/5] Multi-epoch stability test (5 epochs)...')
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=5)
        for ep in range(5):
            loss = train_epoch(model, train_loader, opt, 'cpu', wa, ws)
            sched.step()
            assert not np.isnan(loss), f'NaN loss at epoch {ep}'
        metrics_final = evaluate(model, val_loader, 'cpu')
        print(f'  OK: final combined BA = {metrics_final["combined"]:.4f}')

        print('\n' + '=' * 60)
        print('ALL SMOKE TESTS PASSED')
        print('=' * 60)
        print(f'\nThe pipeline is ready for real data extraction.')
        print(f'Next: run extract scripts with --num-frames 4 on a small subset first.')

    except Exception as e:
        print(f'\n  FAILED: {e}')
        import traceback
        traceback.print_exc()
        errors.append(str(e))

    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)

    return len(errors) == 0


if __name__ == '__main__':
    success = run_smoke_test()
    sys.exit(0 if success else 1)
