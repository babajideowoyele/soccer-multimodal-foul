"""
4M-21 feature extraction wrapper.

Supports two modes:
  - Encoder features: fast, single forward pass, 2048-dim cross-modal representation
  - Multi-modal generation: slower, produces DINOv2/CLIP/pose/depth tokens
"""

import torch
import torch.nn as nn
import numpy as np
from einops import repeat

from fourm.models.fm import FM
from fourm.models.generate import GenerationSampler, init_empty_target_modality, init_full_input_modality
from fourm.data.modality_transforms import RGBTransform


def load_4m21(model_name: str = 'EPFL-VILAB/4M-21_XL', device: str = 'cuda'):
    """Load 4M-21 model from HuggingFace Hub."""
    print(f'Loading {model_name}...')
    fm = FM.from_pretrained(model_name)
    fm = fm.to(device).eval()
    sampler = GenerationSampler(fm)
    print(f'Loaded. Encoder dim: {fm.encoder[0].attn.qkv.in_features}')
    return fm, sampler


def prepare_rgb(frame_rgb: np.ndarray, image_size: int = 224) -> torch.Tensor:
    """Prepare an RGB frame (H,W,3 uint8) for 4M-21."""
    import cv2
    frame_rgb = cv2.resize(frame_rgb, (image_size, image_size))
    transform = RGBTransform(imagenet_default_mean_and_std=True)
    return transform.forward(frame_rgb).unsqueeze(0)  # (1, 3, 224, 224)


@torch.no_grad()
def extract_encoder_features(
    model: FM,
    rgb_batch: torch.Tensor,
    device: str = 'cuda',
) -> torch.Tensor:
    """
    Extract 4M-21 encoder features from a batch of RGB frames.

    Args:
        model: 4M-21 FM model
        rgb_batch: (B, 3, 224, 224) normalized tensor

    Returns:
        pooled: (B, D) mean-pooled encoder features (D=2048 for XL)
        tokens: (B, N, D) raw encoder token outputs
    """
    B = rgb_batch.shape[0]
    rgb_batch = rgb_batch.to(device)

    # Build modality dict
    num_patches = (rgb_batch.shape[2] // 16) * (rgb_batch.shape[3] // 16)
    mod_dict = {
        'rgb@224': {
            'tensor': rgb_batch,
            'input_mask': torch.zeros(B, num_patches, dtype=torch.bool, device=device),
        }
    }

    # Encoder embeddings
    encoder_mod_dict = {
        mod: model.encoder_embeddings[mod](d)
        for mod, d in mod_dict.items()
        if mod in model.encoder_embeddings
    }

    # Concatenate tokens
    encoder_tokens_all, emb_all, encoder_mask_all, mod_mask_all = model.cat_encoder_tensors(encoder_mod_dict)
    num_encoder_tokens = (~encoder_mask_all).sum(dim=1).max().item()

    # Sort by mask
    mask_arange = torch.arange(encoder_mask_all.shape[1], device=device).unsqueeze(0) * 1e-6
    ids_shuffle = torch.argsort(encoder_mask_all.float() + mask_arange, dim=1)
    ids_keep = ids_shuffle[:, :num_encoder_tokens]

    encoder_tokens = torch.gather(
        encoder_tokens_all, dim=1,
        index=repeat(ids_keep, 'b n -> b n d', d=encoder_tokens_all.shape[2])
    )
    encoder_emb = torch.gather(
        emb_all, dim=1,
        index=repeat(ids_keep, 'b n -> b n d', d=emb_all.shape[2])
    )
    encoder_mask = torch.gather(encoder_mask_all, dim=1, index=ids_keep)

    # Register tokens
    if model.num_register_tokens > 0:
        reg = repeat(model.register_tokens, '() n d -> b n d', b=B)
        encoder_tokens = torch.cat([reg, encoder_tokens], dim=1)
        encoder_emb = torch.cat([torch.zeros_like(reg), encoder_emb], dim=1)
        encoder_mask = torch.cat([
            torch.zeros(B, reg.shape[1], dtype=torch.bool, device=device),
            encoder_mask
        ], dim=1)

    encoder_tokens[encoder_mask] = 0.
    encoder_emb[encoder_mask] = 0.
    encoder_mask_3d = encoder_mask.unsqueeze(1)

    # Forward through encoder
    x = encoder_tokens + encoder_emb
    x = model.forward_encoder(x, encoder_mask=encoder_mask_3d)

    # Pool over valid tokens
    valid = ~encoder_mask
    if model.num_register_tokens > 0:
        valid[:, :model.num_register_tokens] = False

    x_masked = x * valid.unsqueeze(-1).float()
    pooled = x_masked.sum(dim=1) / valid.sum(dim=1, keepdim=True).float().clamp(min=1)

    return pooled.cpu(), x.cpu()


@torch.no_grad()
def extract_multimodal_tokens(
    sampler: GenerationSampler,
    rgb_tensor: torch.Tensor,
    target_modalities: list = None,
    device: str = 'cuda',
) -> dict:
    """
    Generate multi-modal tokens from a single RGB frame.

    Args:
        sampler: 4M GenerationSampler
        rgb_tensor: (1, 3, 224, 224)
        target_modalities: list of modality names to generate

    Returns:
        dict of {modality_name: tensor} with generated token IDs
    """
    if target_modalities is None:
        target_modalities = ['tok_dinov2@224', 'tok_clip@224', 'human_poses']

    rgb_tensor = rgb_tensor.to(device)
    mod_dict = init_full_input_modality(sampler.model, 'rgb@224', rgb_tensor, image_size=224)

    for mod in target_modalities:
        mod_dict = init_empty_target_modality(sampler.model, mod, mod_dict, B=1)

    # Minimal generation schedule
    schedule = []
    SCHEDULE_PARAMS = {
        'tok_clip@224': {'tokens_per_target': 196, 'scheme': 'roar', 'temp': 0.01},
        'tok_dinov2@224': {'tokens_per_target': 256, 'scheme': 'roar', 'temp': 0.01},
        'tok_imagebind@224': {'tokens_per_target': 256, 'scheme': 'roar', 'temp': 0.01},
        'human_poses': {'tokens_per_target': 275, 'scheme': 'autoregressive', 'temp': 0.1},
    }

    for mod in target_modalities:
        if mod in SCHEDULE_PARAMS:
            p = SCHEDULE_PARAMS[mod]
            schedule.append({
                'target_domain': mod,
                'scheme': p['scheme'],
                'num_tokens': p['tokens_per_target'],
                'temperature': p['temp'],
                'cfg_scale': 1.0,
                'cfg_cond_domains': [],
            })

    out_dict = sampler.generate(mod_dict, schedule, seed=42)

    result = {}
    for mod in target_modalities:
        if mod in out_dict and 'tensor' in out_dict[mod]:
            result[mod] = out_dict[mod]['tensor'].cpu()

    return result
