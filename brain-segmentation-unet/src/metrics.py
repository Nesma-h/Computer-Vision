"""Binary segmentation metrics."""
import torch


@torch.no_grad()
def dice_score_from_logits(logits, targets, threshold=0.5, smooth=1.0):
    probs = torch.sigmoid(logits)
    preds = (probs >= threshold).float()
    targets = (targets >= 0.5).float()
    dims = (1, 2, 3)
    intersection = (preds * targets).sum(dim=dims)
    denominator = preds.sum(dim=dims) + targets.sum(dim=dims)
    scores = (2.0 * intersection + smooth) / (denominator + smooth)
    return scores.mean().item()


@torch.no_grad()
def iou_score_from_logits(logits, targets, threshold=0.5, smooth=1.0):
    preds = (torch.sigmoid(logits) >= threshold).float()
    targets = (targets >= 0.5).float()
    dims = (1, 2, 3)
    intersection = (preds * targets).sum(dim=dims)
    union = preds.sum(dim=dims) + targets.sum(dim=dims) - intersection
    return ((intersection + smooth) / (union + smooth)).mean().item()
