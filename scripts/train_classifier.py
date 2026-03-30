"""
Foul classifier for all extraction strategies.

Automatically detects feature format from .pt files and builds the appropriate model.
"""

import os
import json
import argparse
from collections import Counter

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import numpy as np
from sklearn.metrics import balanced_accuracy_score

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.data_utils import ACTION_MAP, SEVERITY_MAP, should_skip, parse_label


class FoulDataset(Dataset):
    """Unified dataset that handles all feature formats."""

    def __init__(self, feature_dir, data_root, split, max_views=4):
        self.feature_dir = feature_dir
        self.max_views = max_views

        ann_path = os.path.join(data_root, split, 'annotations.json')
        with open(ann_path) as f:
            ann = json.load(f)

        self.samples = []
        skipped = 0
        for idx_str, action in ann.get('Actions', {}).items():
            idx = int(idx_str)
            path = os.path.join(feature_dir, f'action_{idx}.pt')
            if not os.path.exists(path):
                continue

            if should_skip(action):
                skipped += 1
                continue

            labels = parse_label(action)
            self.samples.append({
                'path': path,
                'action': labels['action'],
                'severity': labels['severity'],
            })

        if skipped > 0:
            print(f'  {split}: loaded {len(self.samples)}, skipped {skipped} ambiguous samples')

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        data = torch.load(s['path'], weights_only=True, map_location='cpu')
        num_views = data.get('num_views', 1)

        # Auto-detect feature format — check queries BEFORE pooled,
        # since query dicts often also contain per_view_pooled as a convenience
        if 'per_view_queries' in data:
            features = data['per_view_queries']  # (4, num_q, D)
            feat_type = 'queries'
        elif 'encoder_pooled' in data:
            features = data['encoder_pooled']  # (4, D)
            feat_type = 'pooled'
        elif 'per_view_pooled' in data:
            features = data['per_view_pooled']  # (4, D)
            feat_type = 'pooled'
        elif 'cross_view_pooled' in data:
            # Use cross-view as single vector, broadcast to views for compatibility
            cv = data['cross_view_pooled']  # (D,)
            features = cv.unsqueeze(0).expand(self.max_views, -1).clone()
            features[1:] = 0  # Only first "view" has data
            num_views = 1
            feat_type = 'pooled'
        else:
            raise ValueError(f'Unknown feature format in {s["path"]}')

        mask = torch.zeros(self.max_views, dtype=torch.bool)
        mask[:num_views] = True

        return features, mask, s['action'], s['severity'], feat_type


class PooledClassifier(nn.Module):
    """Classifier for pooled features (Strategies A, C-pooled, D-pooled)."""

    def __init__(self, feat_dim, dropout=0.3):
        super().__init__()
        self.view_embed = nn.Embedding(2, feat_dim)
        self.proj = nn.Sequential(
            nn.Linear(feat_dim, feat_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(feat_dim // 2, feat_dim // 4),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        h = feat_dim // 4
        self.head_action = nn.Linear(h, 8)
        self.head_severity = nn.Linear(h, 4)

    def forward(self, features, mask):
        B, V, D = features.shape
        vt = torch.ones(B, V, dtype=torch.long, device=features.device)
        vt[:, 0] = 0
        features = features + self.view_embed(vt)
        features[~mask] = float('-inf')
        pooled = features.max(dim=1).values
        x = self.proj(pooled)
        return self.head_action(x), self.head_severity(x)


class QueryClassifier(nn.Module):
    """Classifier for query features (Strategies C, D, E with full queries)."""

    def __init__(self, embed_dim=1024, num_queries=200, dropout=0.3):
        super().__init__()
        self.query_attn = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 4),
            nn.GELU(),
            nn.Linear(embed_dim // 4, 1),
        )
        self.view_embed = nn.Embedding(2, embed_dim)
        self.dropout = nn.Dropout(dropout)
        self.proj = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        h = embed_dim // 2
        self.head_action = nn.Linear(h, 8)
        self.head_severity = nn.Linear(h, 4)

    def forward(self, features, mask):
        B, V, Q, D = features.shape
        # Attention-pool queries
        scores = self.query_attn(features).squeeze(-1).softmax(dim=-1)  # (B, V, Q)
        view_feats = torch.einsum('bvq, bvqd -> bvd', scores, features)
        # View embed + max pool
        vt = torch.ones(B, V, dtype=torch.long, device=features.device)
        vt[:, 0] = 0
        view_feats = view_feats + self.view_embed(vt)
        view_feats[~mask] = float('-inf')
        pooled = view_feats.max(dim=1).values
        x = self.dropout(pooled)
        x = self.proj(x)
        return self.head_action(x), self.head_severity(x)


def detect_feature_format(feature_dir):
    """Detect feature format from first .pt file."""
    split_dir = feature_dir
    for f in os.listdir(split_dir):
        if f.endswith('.pt'):
            data = torch.load(os.path.join(split_dir, f), weights_only=True, map_location='cpu')
            if 'per_view_queries' in data:
                q = data['per_view_queries']
                return 'queries', q.shape[-1], q.shape[-2]
            elif 'encoder_pooled' in data:
                return 'pooled', data['encoder_pooled'].shape[-1], 0
            elif 'per_view_pooled' in data:
                return 'pooled', data['per_view_pooled'].shape[-1], 0
            elif 'cross_view_pooled' in data:
                return 'pooled', data['cross_view_pooled'].shape[-1], 0
    raise ValueError(f'No .pt files found in {split_dir}')


def compute_class_weights(dataset, key='action'):
    counts = Counter()
    for _, _, a, s, _ in dataset:
        counts[a if key == 'action' else s] += 1
    n = 8 if key == 'action' else 4
    w = torch.zeros(n)
    total = sum(counts.values())
    for c, cnt in counts.items():
        w[c] = total / (n * max(cnt, 1))
    return w


def train_epoch(model, loader, optimizer, device, wa, ws):
    model.train()
    total = 0
    for features, mask, al, sl, ft in loader:
        features, mask = features.to(device), mask.to(device)
        al, sl = al.to(device).long(), sl.to(device).long()
        a_log, s_log = model(features, mask)
        loss = 0.4 * F.cross_entropy(a_log, al, weight=wa.to(device)) + 0.6 * F.cross_entropy(s_log, sl, weight=ws.to(device))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total += loss.item()
    return total / max(len(loader), 1)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    ap, at, sp, st = [], [], [], []
    for features, mask, al, sl, ft in loader:
        features, mask = features.to(device), mask.to(device)
        a_log, s_log = model(features, mask)
        ap.append(a_log.argmax(1).cpu()); at.append(al)
        sp.append(s_log.argmax(1).cpu()); st.append(sl)
    ap, at = torch.cat(ap).numpy(), torch.cat(at).numpy()
    sp, st = torch.cat(sp).numpy(), torch.cat(st).numpy()
    ba_a = balanced_accuracy_score(at, ap)
    ba_s = balanced_accuracy_score(st, sp)
    return {'ba_action': ba_a, 'ba_severity': ba_s, 'combined': (ba_a + ba_s) / 2}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--feature-dir', required=True)
    parser.add_argument('--data-root', required=True)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--dropout', type=float, default=0.3)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--save-path', default='best_model.pth')
    args = parser.parse_args()

    # Auto-detect format
    fmt, dim, num_q = detect_feature_format(os.path.join(args.feature_dir, 'train'))
    print(f'Detected: {fmt}, dim={dim}, num_queries={num_q}')

    train_ds = FoulDataset(os.path.join(args.feature_dir, 'train'), args.data_root, 'train')
    val_ds = FoulDataset(os.path.join(args.feature_dir, 'val'), args.data_root, 'val')
    print(f'Train: {len(train_ds)}, Val: {len(val_ds)}')

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=4)

    wa = compute_class_weights(train_ds, 'action')
    ws = compute_class_weights(train_ds, 'severity')

    if fmt == 'queries':
        model = QueryClassifier(embed_dim=dim, num_queries=num_q, dropout=args.dropout)
    else:
        model = PooledClassifier(feat_dim=dim, dropout=args.dropout)

    model = model.to(args.device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    best = 0
    for ep in range(args.epochs):
        loss = train_epoch(model, train_loader, opt, args.device, wa, ws)
        m = evaluate(model, val_loader, args.device)
        sched.step()
        tag = ' *' if m['combined'] > best else ''
        if m['combined'] > best:
            best = m['combined']
            torch.save(model.state_dict(), args.save_path)
        print(f"Ep {ep+1:3d} | loss={loss:.4f} | BA_a={m['ba_action']:.4f} BA_s={m['ba_severity']:.4f} comb={m['combined']:.4f}{tag}")

    print(f'\nBest combined: {best:.4f}')


if __name__ == '__main__':
    main()
