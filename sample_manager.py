"""Sample archive and upload management for NeuroRefine AI."""

from __future__ import annotations

import hashlib
import io
from pathlib import Path
from typing import Any

import numpy as np

from config import IMG_SIZE, SAMPLES_DIR


def array_fingerprint(arr: np.ndarray) -> str:
    """Deterministic SHA-256 hex digest of an image array for matching precomputed probability maps."""
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()[:16]


def find_sample_archive(samples_dir: str | Path | None = None) -> Path | None:
    """Locate test_preds.npz or demo_samples.npz inside samples/."""
    base = Path(samples_dir) if samples_dir else SAMPLES_DIR
    for fname in ("test_preds.npz", "demo_samples.npz"):
        cand = base / fname
        if cand.exists():
            return cand
    return None


def load_sample_catalog(archive_path: str | Path | None = None) -> dict[str, Any] | None:
    """Load sample slices and anonymized metadata from an .npz archive."""
    path = Path(archive_path) if archive_path else find_sample_archive()
    if path is None or not path.exists():
        return None

    with np.load(path, allow_pickle=True) as d:
        imgs = d["img"]
        probs = d["prob"].astype(np.float32) if "prob" in d.files else None
        gts = d["gt"].astype(np.uint8) if "gt" in d.files else None
        raw_patients = d["patient"].astype(str) if "patient" in d.files else np.array(["Unknown"] * len(imgs))

    # Map dataset patient strings to anonymized display labels (Patient-01, ...)
    unique_patients = sorted(set(raw_patients.tolist()))
    alias_map = {p: f"Case-{idx + 1:02d}" for idx, p in enumerate(unique_patients)}

    entries: list[dict[str, Any]] = []
    for idx in range(len(imgs)):
        gt_area = int(gts[idx].sum()) if gts is not None else 0
        prob_max = float(probs[idx].max()) if probs is not None else 0.0
        entries.append(
            {
                "index": idx,
                "case_id": alias_map[str(raw_patients[idx])],
                "slice_label": f"{alias_map[str(raw_patients[idx])]} · Slice #{idx:03d}",
                "has_gt": gts is not None,
                "has_tumor": bool(gt_area > 0),
                "gt_area": gt_area,
                "prob_max": prob_max,
                "shape": tuple(int(x) for x in imgs[idx].shape),
                "img_hash": array_fingerprint(imgs[idx]),
            }
        )

    return {
        "path": str(path),
        "img": imgs,
        "prob": probs,
        "gt": gts,
        "entries": entries,
    }


def load_matched_probability_map(
    file_bytes: bytes,
    filename: str,
    expected_img_rgb_256: np.ndarray,
) -> tuple[np.ndarray, str]:
    """
    Load an optional precomputed probability map (.npy or .npz).

    If an .npz includes an `img` array, verifies exact match against `expected_img_rgb_256`.
    """
    ext = Path(filename).suffix.lower()
    if ext == ".npy":
        prob = np.load(io.BytesIO(file_bytes), allow_pickle=False)
    elif ext == ".npz":
        with np.load(io.BytesIO(file_bytes), allow_pickle=False) as z:
            if "prob" not in z.files:
                raise ValueError("Uploaded .npz probability file must contain a 'prob' array.")
            if "img" in z.files:
                ref_img = z["img"][0] if z["img"].ndim == 4 else z["img"]
                if array_fingerprint(ref_img) != array_fingerprint(expected_img_rgb_256):
                    raise ValueError(
                        "Uploaded probability map does not match the active MRI slice. "
                        "Running live U-Net inference instead."
                    )
            prob = z["prob"]
            if prob.ndim == 3:
                prob = prob[0]
    else:
        raise ValueError("Precomputed probability maps must be .npy or .npz files.")

    prob = np.asarray(prob, dtype=np.float32)
    if prob.shape != IMG_SIZE:
        raise ValueError(f"Expected probability map of shape {IMG_SIZE}, got {prob.shape}.")
    if not np.isfinite(prob).all():
        raise ValueError("Probability map contains NaN or Inf values.")
    if float(prob.min()) < -1e-4 or float(prob.max()) > 1.0 + 1e-4:
        raise ValueError(f"Probability values must be in [0, 1], got [{prob.min():.3f}, {prob.max():.3f}].")

    return np.clip(prob, 0.0, 1.0), "Matched precomputed probability map"
