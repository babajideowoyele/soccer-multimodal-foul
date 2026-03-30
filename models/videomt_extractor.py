"""
Standalone VidEoMT query extractor.

Loads VidEoMT-L weights and exposes a clean interface for extracting
per-frame query embeddings with temporal propagation. No detectron2
config/registry needed — we instantiate VidEoMT_CLASS directly.
"""

import sys
import torch
import torch.nn as nn
from pathlib import Path


def load_videomt(
    checkpoint_path: str,
    videomt_repo: str = 'deps/videomt',
    device: str = 'cuda',
    img_size: int = 640,
    num_queries: int = 200,
    segmenter_blocks: list = None,
) -> nn.Module:
    """
    Load VidEoMT-L from checkpoint.

    Args:
        checkpoint_path: path to .pth file (e.g. ovis_vit_large_52.5.pth)
        videomt_repo: path to cloned videomt repo
        device: cuda device
        img_size: input resolution (default 640 for VidEoMT-L)
        num_queries: number of object queries (default 200)
        segmenter_blocks: which ViT blocks are segmenter blocks

    Returns:
        VidEoMT_CLASS model in eval mode
    """
    if segmenter_blocks is None:
        segmenter_blocks = [20, 21, 22, 23]

    # Add videomt to path
    sys.path.insert(0, str(Path(videomt_repo).resolve()))
    from videomt.modeling.backbone.videomt import VidEoMT_CLASS

    model = VidEoMT_CLASS(
        img_size=img_size,
        num_classes=25,  # OVIS categories — ignored, we don't use the heads
        name='vit_large_patch14_reg4_dinov2',
        num_frames=1,
        num_q=num_queries,
        segmenter_blocks=segmenter_blocks,
    )

    # Load checkpoint
    ckpt = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    state_dict = ckpt.get('model', ckpt)

    # Strip detectron2's 'backbone.' prefix
    cleaned = {}
    for k, v in state_dict.items():
        new_key = k.replace('backbone.', '', 1) if k.startswith('backbone.') else k
        cleaned[new_key] = v

    missing, unexpected = model.load_state_dict(cleaned, strict=False)
    print(f'VidEoMT loaded: {len(cleaned)} keys, {len(missing)} missing, {len(unexpected)} unexpected')

    return model.to(device).eval()


@torch.no_grad()
def extract_queries_per_view(
    model,
    frames: torch.Tensor,
    device: str = 'cuda',
) -> torch.Tensor:
    """
    Process frames through VidEoMT with query propagation within one view.

    Args:
        model: VidEoMT_CLASS model
        frames: (T, 3, H, W) tensor, normalized with DINOv2 stats

    Returns:
        queries: (T, num_q, embed_dim) — query embeddings per frame
    """
    model._clear_memory()
    all_queries = []

    for t in range(frames.shape[0]):
        frame = frames[t:t + 1].to(device)

        x = model.encoder.backbone.patch_embed(frame)
        _, H_g, W_g, _ = x.shape
        x = model.encoder.backbone._pos_embed(x)
        x = model.encoder.backbone.patch_drop(x)
        x = model.encoder.backbone.norm_pre(x)

        # Backbone blocks
        x = model.backbone_patch_token(
            x, model.encoder.backbone.blocks[:model.segmenter_blocks[0]]
        )

        # Segmenter blocks with query propagation
        q_input = (
            model.q.weight[None, :, :]
            if model.last_query_embed is None
            else model.last_query_embed
        )
        x_frame = torch.cat([q_input, x], dim=1)

        for block in model.encoder.backbone.blocks[
            model.segmenter_blocks[0]:model.segmenter_blocks[-1] + 1
        ]:
            x_frame = x_frame + block.drop_path1(
                block.ls1(model._attn(block.attn, block.norm1(x_frame), None))
            )
            x_frame = x_frame + block.drop_path2(
                block.ls2(block.mlp(block.norm2(x_frame)))
            )

        # Update memory
        propag_query = model.query_updater(x_frame[:, :model.num_q, :])
        model.last_query_embed = propag_query + model.q.weight[None, :, :]

        # Save normalized queries
        normed = model.encoder.backbone.norm(x_frame)
        all_queries.append(normed[:, :model.num_q, :].squeeze(0).cpu())

    return torch.stack(all_queries)  # (T, num_q, D)


@torch.no_grad()
def extract_queries_cross_view(
    model,
    views: list,
    device: str = 'cuda',
) -> torch.Tensor:
    """
    Process multiple views sequentially, propagating queries ACROSS views.

    This is the novel approach: queries carry temporal memory from
    View 1 into View 2, so the final queries encode cross-view context.

    Args:
        model: VidEoMT_CLASS model
        views: list of (T, 3, H, W) tensors, one per camera view

    Returns:
        final_queries: (num_q, embed_dim) — queries after seeing all views
        per_view_queries: list of (T, num_q, embed_dim) per view
    """
    model._clear_memory()
    per_view_queries = []

    for view_frames in views:
        # DON'T clear memory between views — this is the key
        view_queries = []
        for t in range(view_frames.shape[0]):
            frame = view_frames[t:t + 1].to(device)

            x = model.encoder.backbone.patch_embed(frame)
            _, H_g, W_g, _ = x.shape
            x = model.encoder.backbone._pos_embed(x)
            x = model.encoder.backbone.patch_drop(x)
            x = model.encoder.backbone.norm_pre(x)

            x = model.backbone_patch_token(
                x, model.encoder.backbone.blocks[:model.segmenter_blocks[0]]
            )

            q_input = (
                model.q.weight[None, :, :]
                if model.last_query_embed is None
                else model.last_query_embed
            )
            x_frame = torch.cat([q_input, x], dim=1)

            for block in model.encoder.backbone.blocks[
                model.segmenter_blocks[0]:model.segmenter_blocks[-1] + 1
            ]:
                x_frame = x_frame + block.drop_path1(
                    block.ls1(model._attn(block.attn, block.norm1(x_frame), None))
                )
                x_frame = x_frame + block.drop_path2(
                    block.ls2(block.mlp(block.norm2(x_frame)))
                )

            propag_query = model.query_updater(x_frame[:, :model.num_q, :])
            model.last_query_embed = propag_query + model.q.weight[None, :, :]

            normed = model.encoder.backbone.norm(x_frame)
            view_queries.append(normed[:, :model.num_q, :].squeeze(0).cpu())

        per_view_queries.append(torch.stack(view_queries))

    # Final queries encode all views
    final_queries = model.last_query_embed.squeeze(0).cpu()

    return final_queries, per_view_queries


@torch.no_grad()
def extract_hybrid_queries(
    videomt_model,
    fourm_encoder_features: torch.Tensor,
    device: str = 'cuda',
) -> torch.Tensor:
    """
    Strategy E: Feed 4M-21 encoder features into VidEoMT's segmenter blocks.

    Instead of VidEoMT's own ViT backbone producing patch tokens,
    we substitute 4M-21's encoder output as the patch token input.
    VidEoMT's learned queries then attend to these richer tokens.

    Args:
        videomt_model: VidEoMT_CLASS model
        fourm_encoder_features: (T, N_tokens, 2048) — 4M-21 encoder output per frame
            N_tokens = (img_size / patch_size)^2, e.g. 196 for 224/16
        device: cuda device

    Returns:
        final_queries: (num_q, D) — queries after temporal propagation over 4M features
    """
    videomt_model._clear_memory()
    D_videomt = videomt_model.embed_dim  # 1024 for ViT-L

    # Project 4M features (2048) to VidEoMT dimension (1024)
    # We use a simple linear projection — in practice this should be a learned layer
    # but for frozen extraction we just truncate or average
    T, N, D_4m = fourm_encoder_features.shape

    if D_4m != D_videomt:
        # Simple projection: take first D_videomt dims
        # (replace with a learned linear if fine-tuning)
        proj = fourm_encoder_features[:, :, :D_videomt]
    else:
        proj = fourm_encoder_features

    for t in range(T):
        x = proj[t:t + 1].to(device)  # (1, N, D)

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

    normed = videomt_model.encoder.backbone.norm(x_frame)
    return normed[:, :videomt_model.num_q, :].squeeze(0).cpu()
