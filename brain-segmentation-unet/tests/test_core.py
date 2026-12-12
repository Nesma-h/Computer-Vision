import torch

from src.losses import DiceBCELoss
from src.metrics import dice_score_from_logits, iou_score_from_logits


def test_loss_is_finite():
    logits = torch.zeros(2, 1, 32, 32, requires_grad=True)
    targets = torch.zeros(2, 1, 32, 32)
    targets[:, :, 8:20, 8:20] = 1
    loss = DiceBCELoss()(logits, targets)
    assert torch.isfinite(loss)
    loss.backward()
    assert logits.grad is not None


def test_perfect_prediction_metrics():
    targets = torch.zeros(1, 1, 16, 16)
    targets[:, :, 4:10, 4:10] = 1
    logits = torch.where(targets > 0, 10.0, -10.0)
    assert dice_score_from_logits(logits, targets) > 0.99
    assert iou_score_from_logits(logits, targets) > 0.99
