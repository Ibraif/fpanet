"""Loss and metrics for binary segmentation."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class BCEDiceLoss(nn.Module):
    """L = w * BCE + (1 - w) * (1 - softDice), eq. (5). Dice is pooled over the batch so that
    empty masks (78% of images) do not produce undefined per-image terms."""

    def __init__(self, bce_weight=0.5, smooth=1.0):
        super().__init__()
        self.w, self.smooth = bce_weight, smooth

    def forward(self, logits, target):
        logits, target = logits.float(), target.float()
        bce = F.binary_cross_entropy_with_logits(logits, target)
        p = torch.sigmoid(logits)
        inter = (p * target).sum()
        dice = (2 * inter + self.smooth) / (p.sum() + target.sum() + self.smooth)
        return self.w * bce + (1 - self.w) * (1 - dice)


@torch.no_grad()
def per_image_scores(prob, target, thr=0.5, min_area=0):
    """Per-image Dice and IoU on binarised predictions.

    Follows the SIIM-ACR convention: an empty prediction on an empty mask scores 1, a non-empty
    prediction on an empty mask scores 0. Predictions with fewer than min_area pixels are cleared.
    Returns tensors of shape [B].
    """
    pred = (prob > thr).float().flatten(1)
    tgt = target.float().flatten(1)
    if min_area > 0:
        pred = pred * (pred.sum(1, keepdim=True) >= min_area)
    inter = (pred * tgt).sum(1)
    ps, ts = pred.sum(1), tgt.sum(1)
    both_empty = (ps == 0) & (ts == 0)
    dice = torch.where(both_empty, torch.ones_like(inter), 2 * inter / (ps + ts).clamp(min=1))
    iou = torch.where(both_empty, torch.ones_like(inter), inter / (ps + ts - inter).clamp(min=1))
    return dice, iou
