"""Exact evaluation metrics matching rl_refinement_colab_(4).ipynb Cell 8."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt

K3 = np.ones((3, 3), np.uint8)


def dice1(m: np.ndarray, g: np.ndarray, eps: float = 1e-7) -> float:
    """Dice coefficient for a single 2D binary mask pair."""
    m_b, g_b = m.astype(bool), g.astype(bool)
    inter = np.logical_and(m_b, g_b).sum()
    return float((2 * inter + eps) / (m_b.sum() + g_b.sum() + eps))


def iou1(m: np.ndarray, g: np.ndarray, eps: float = 1e-7) -> float:
    """Intersection over Union for a single 2D binary mask pair."""
    m_b, g_b = m.astype(bool), g.astype(bool)
    inter = np.logical_and(m_b, g_b).sum()
    union = np.logical_or(m_b, g_b).sum()
    return float((inter + eps) / (union + eps))


def dice_np(pred: np.ndarray, gt: np.ndarray, eps: float = 1e-7) -> np.ndarray:
    """Per-image Dice over batch (N, H, W)."""
    pred_b, gt_b = pred.astype(bool), gt.astype(bool)
    inter = (pred_b & gt_b).sum((1, 2))
    return (2 * inter + eps) / (pred_b.sum((1, 2)) + gt_b.sum((1, 2)) + eps)


def iou_np(pred: np.ndarray, gt: np.ndarray, eps: float = 1e-7) -> np.ndarray:
    """Per-image IoU over batch (N, H, W)."""
    pred_b, gt_b = pred.astype(bool), gt.astype(bool)
    inter = (pred_b & gt_b).sum((1, 2))
    union = (pred_b | gt_b).sum((1, 2))
    return (inter + eps) / (union + eps)


def _surface(m: np.ndarray) -> np.ndarray:
    """Exact surface extractor from rl_refinement_colab_(4).ipynb Cell 8."""
    m_u8 = m.astype(np.uint8)
    return (m_u8 > 0) & (cv2.erode(m_u8, K3) == 0)


def hd95_single(pred: np.ndarray, gt: np.ndarray) -> float:
    """95th-percentile Hausdorff distance (pixels) for one image; NaN if either mask is empty."""
    pred_b, gt_b = pred.astype(bool), gt.astype(bool)
    if pred_b.sum() == 0 or gt_b.sum() == 0:
        return float("nan")
    d_to_pred = distance_transform_edt(~pred_b)
    d_to_gt = distance_transform_edt(~gt_b)
    sp, sg = _surface(pred_b), _surface(gt_b)
    d = np.concatenate([d_to_gt[sp], d_to_pred[sg]])
    return float(np.percentile(d, 95))


def boundary_f1(pred: np.ndarray, gt: np.ndarray, tol: float = 2.0) -> float:
    """Boundary F1 with a pixel tolerance of `tol`."""
    pb, gb = bool(pred.any()), bool(gt.any())
    if not pb and not gb:
        return 1.0
    if not pb or not gb:
        return 0.0
    sp, sg = _surface(pred), _surface(gt)
    d_gt = distance_transform_edt(~sg)
    d_pr = distance_transform_edt(~sp)
    prec = float((d_gt[sp] <= tol).mean())
    rec = float((d_pr[sg] <= tol).mean())
    return 0.0 if (prec + rec) == 0 else float(2 * prec * rec / (prec + rec))


def evaluate_masks(pred: np.ndarray, gt: np.ndarray) -> dict[str, Any]:
    """Batch metrics reported separately for tumor slices and empty slices."""
    has_tumor = gt.reshape(len(gt), -1).sum(1) > 0
    empty = ~has_tumor
    d, i = dice_np(pred, gt), iou_np(pred, gt)
    h = np.array([hd95_single(p, g) for p, g in zip(pred, gt)])
    return {
        "n_tumor_slices": int(has_tumor.sum()),
        "dice_tumor": float(d[has_tumor].mean()) if has_tumor.any() else float("nan"),
        "iou_tumor": float(i[has_tumor].mean()) if has_tumor.any() else float("nan"),
        "hd95_tumor": float(np.nanmean(h[has_tumor])) if np.isfinite(h[has_tumor]).any() else float("nan"),
        "n_empty_slices": int(empty.sum()),
        "false_pos_rate_empty": float((pred[empty].reshape(empty.sum(), -1).sum(1) > 0).mean())
        if empty.any()
        else float("nan"),
    }


def evaluate_single_slice(pred: np.ndarray, gt: np.ndarray) -> dict[str, Any]:
    """Compute all single-slice evaluation metrics against ground truth."""
    pred_b = (pred > 0).astype(np.uint8)
    gt_b = (gt > 0).astype(np.uint8)
    gt_area = int(gt_b.sum())
    pred_area = int(pred_b.sum())
    is_empty = gt_area == 0
    return {
        "dice": dice1(pred_b, gt_b),
        "iou": iou1(pred_b, gt_b),
        "hd95": hd95_single(pred_b, gt_b),
        "boundary_f1": boundary_f1(pred_b, gt_b, tol=2.0),
        "pred_area": pred_area,
        "gt_area": gt_area,
        "is_empty_gt": is_empty,
        "false_positive_on_empty": (pred_area > 0) if is_empty else None,
    }
