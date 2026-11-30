"""RL refinement core: exact state features, observation normalization, actions, and inference loop."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from scipy.ndimage import binary_fill_holes

from config import (
    ACTION_DISPLAY,
    ACTION_NAMES,
    CLASSICAL_ACTIONS,
    DEFAULT_A2C_PATH,
    HORIZON,
    INITIAL_PREV_ACTION,
    MIN_AREA,
    OBS_CLIP,
    OBS_DIM,
    UNET_THRESHOLD,
)
from metrics import K3, boundary_f1, dice1, hd95_single, iou1

N_ACTIONS = len(ACTION_NAMES)


def remove_small(m: np.ndarray, min_area: int = MIN_AREA) -> np.ndarray:
    """Remove 8-connected components smaller than `min_area` pixels (Cell 10)."""
    m_u8 = m.astype(np.uint8)
    if m_u8.sum() == 0:
        return m_u8
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m_u8, connectivity=8)
    keep = np.zeros(n, dtype=bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_area
    return keep[lab].astype(np.uint8)


def keep_largest(m: np.ndarray) -> np.ndarray:
    """Keep only the largest 8-connected component (Cell 10)."""
    m_u8 = m.astype(np.uint8)
    if m_u8.sum() == 0:
        return m_u8
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m_u8, connectivity=8)
    if n <= 2:
        return m_u8
    idx = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return (lab == idx).astype(np.uint8)


def apply_action(mask: np.ndarray, prob: np.ndarray, a: int) -> np.ndarray:
    """Deterministic mask update matching rl_refinement_colab_(4).ipynb Cell 10."""
    m = mask.astype(np.uint8)
    p = prob.astype(np.float32)
    if a == 0:  # stop
        return m
    if a == 1:  # dilate
        return cv2.dilate(m, K3)
    if a == 2:  # erode
        return cv2.erode(m, K3)
    if a == 3:  # open
        return cv2.morphologyEx(m, cv2.MORPH_OPEN, K3)
    if a == 4:  # close
        return cv2.morphologyEx(m, cv2.MORPH_CLOSE, K3)
    if a == 5:  # fill_holes
        return binary_fill_holes(m).astype(np.uint8)
    if a == 6:  # remove_small
        return remove_small(m, min_area=MIN_AREA)
    if a == 7:  # keep_largest
        return keep_largest(m)
    if a == 8:  # grow_uncertain (3x3 neighbor & prob > 0.3)
        return np.logical_or(m > 0, np.logical_and(cv2.dilate(m, K3) > 0, p > 0.3)).astype(np.uint8)
    if a == 9:  # prune_low_conf (prob >= 0.7)
        return np.logical_and(m > 0, p >= 0.7).astype(np.uint8)
    raise ValueError(f"Unknown action index: {a}")


def _comp_stats(m: np.ndarray) -> tuple[int, float, int]:
    """Connected-component summary matching Cell 43."""
    if m.sum() == 0:
        return 0, 0.0, 0
    n, _lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    areas = st[1:, cv2.CC_STAT_AREA]
    return int(n - 1), float(areas.max() / areas.sum()), int((areas < MIN_AREA).sum())


def state_features(mask: np.ndarray, prob: np.ndarray, img: np.ndarray, t: int, last_a: int) -> np.ndarray:
    """Exact 34-dimensional feature vector from rl_refinement_colab_(4).ipynb Cell 43 (never uses GT)."""
    m = mask.astype(np.uint8)
    p = prob.astype(np.float32)
    A = float(m.sum())
    ring = (cv2.dilate(m, K3, iterations=2) > 0) & (m == 0)
    inside, outside = m > 0, m == 0
    n_c, big_frac, n_small = _comp_stats(m)
    holes = float(binary_fill_holes(m).sum() - A)

    f = [t / HORIZON, np.log1p(A), A / 65536.0, n_c, big_frac, n_small, holes / (A + 1)]
    f += [
        p[inside].mean() if A else 0.0,
        p[inside].min() if A else 0.0,
        p[ring].mean() if ring.any() else 0.0,
        p[outside].max() if outside.any() else 0.0,
    ]
    for th in (0.1, 0.3, 0.5, 0.7, 0.9):
        f.append(np.log1p((p > th).sum()) - np.log1p(A))
    f += [
        float(((p > 0.3) & ring).sum()) / (A + 1),
        float(((p < 0.7) & inside).sum()) / (A + 1),
    ]
    for c in range(3):
        im = img[..., c].astype(np.float32) / 255.0
        f += [im[inside].mean() if A else 0.0, im[ring].mean() if ring.any() else 0.0]

    la = np.zeros(N_ACTIONS, dtype=np.float32)
    la[int(last_a)] = 1.0
    vec = np.concatenate([np.array(f, dtype=np.float32), la])
    assert vec.shape == (OBS_DIM,), f"Expected {OBS_DIM} features, got {vec.shape}"
    return vec


def rl_obs(f: np.ndarray) -> np.ndarray:
    """Exact observation normalization matching rl_refinement_colab_(4).ipynb Cell 44."""
    obs = f.astype(np.float32).copy()
    obs[1] /= 10.0
    obs[3] = np.log1p(obs[3])
    obs[5] = np.log1p(obs[5])
    obs[6] = np.log1p(obs[6])
    obs[11:16] /= 5.0
    obs[16] = np.log1p(obs[16])
    obs[17] = np.log1p(obs[17])
    return np.clip(obs, OBS_CLIP[0], OBS_CLIP[1])


def load_rl_agent(model_path: str | Path | None = None):
    """Load the trained Stable-Baselines3 A2C agent on CPU."""
    # The saved agent was serialized with NumPy 2, while TensorFlow 2.16
    # currently requires NumPy <2. Alias NumPy 1.x's equivalent module path
    # so pickle can resolve references such as ``numpy._core.numeric``.
    import importlib
    import sys

    try:
        importlib.import_module("numpy._core.numeric")
    except ModuleNotFoundError:
        numpy_core = importlib.import_module("numpy.core")
        sys.modules.setdefault("numpy._core", numpy_core)
        sys.modules.setdefault(
            "numpy._core.numeric", importlib.import_module("numpy.core.numeric")
        )

    # NumPy 2 pickles Generator objects by passing a BitGenerator class to
    # __generator_ctor. NumPy 1.26's pickle helper only accepts a name string.
    import numpy.random._pickle as numpy_pickle

    def compatible_bit_generator_ctor(bit_generator="MT19937"):
        if isinstance(bit_generator, np.random.BitGenerator):
            return bit_generator
        if isinstance(bit_generator, type) and issubclass(bit_generator, np.random.BitGenerator):
            return bit_generator()
        return numpy_pickle.__bit_generator_ctor_original(bit_generator)

    def compatible_generator_ctor(bit_generator_name="MT19937", bit_generator_ctor=None):
        if isinstance(bit_generator_name, np.random.BitGenerator):
            return np.random.Generator(bit_generator_name)
        ctor = bit_generator_ctor or compatible_bit_generator_ctor
        return np.random.Generator(ctor(bit_generator_name))

    if not hasattr(numpy_pickle, "__bit_generator_ctor_original"):
        numpy_pickle.__bit_generator_ctor_original = numpy_pickle.__bit_generator_ctor
    numpy_pickle.__bit_generator_ctor = compatible_bit_generator_ctor
    numpy_pickle.__generator_ctor = compatible_generator_ctor

    from gymnasium import spaces
    from stable_baselines3 import A2C
    from stable_baselines3.common import base_class

    # This legacy checkpoint lacks spaces in its metadata. Restore the known
    # NeuroRefine spaces while SB3 reads it so the saved policy can be loaded.
    original_loader = base_class.load_from_zip_file

    def load_checkpoint_with_spaces(*args, **kwargs):
        data, params, pytorch_variables = original_loader(*args, **kwargs)
        if data is not None:
            data.setdefault(
                "observation_space",
                spaces.Box(
                    low=np.full(OBS_DIM, OBS_CLIP[0], dtype=np.float32),
                    high=np.full(OBS_DIM, OBS_CLIP[1], dtype=np.float32),
                    dtype=np.float32,
                ),
            )
            data.setdefault("action_space", spaces.Discrete(N_ACTIONS))
        return data, params, pytorch_variables

    path = Path(model_path) if model_path else DEFAULT_A2C_PATH
    if not path.exists():
        raise FileNotFoundError(f"A2C model archive not found: {path}")
    base_class.load_from_zip_file = load_checkpoint_with_spaces
    try:
        return A2C.load(str(path), device="cpu")
    finally:
        base_class.load_from_zip_file = original_loader


@dataclass
class RefinementStep:
    """Snapshot of a single RL step (or Step 0 initial state)."""

    step: int
    action_id: int | None
    action_name: str
    action_label: str
    action_category: str
    action_description: str
    prev_action_id: int
    before_mask: np.ndarray
    after_mask: np.ndarray
    raw_features: np.ndarray
    normalized_obs: np.ndarray
    area_before: int
    area_after: int
    area_delta: int
    n_components: int
    holes_pixels: int
    mean_prob_inside: float
    dice: float | None = None
    iou: float | None = None
    hd95: float | None = None
    boundary_f1: float | None = None


def _mask_diagnostics(mask: np.ndarray, prob: np.ndarray) -> tuple[int, int, int, float]:
    m = mask.astype(np.uint8)
    area = int(m.sum())
    n_c, _, _ = _comp_stats(m)
    holes = int(binary_fill_holes(m).sum() - area)
    mean_p = float(prob[m > 0].mean()) if area > 0 else 0.0
    return area, n_c, holes, mean_p


def run_classical_pipeline(prob_256: np.ndarray, actions: list[int] | tuple[int, ...] = CLASSICAL_ACTIONS) -> np.ndarray:
    """Execute the fixed classical post-processing baseline (close + fill_holes)."""
    p = prob_256.astype(np.float32)
    mask = (p > UNET_THRESHOLD).astype(np.uint8)
    for a in actions:
        mask = apply_action(mask, p, int(a))
    return mask


def run_rl_refinement(
    agent,
    img_rgb_256: np.ndarray,
    prob_256: np.ndarray,
    gt_256: np.ndarray | None = None,
    horizon: int = HORIZON,
    threshold: float = UNET_THRESHOLD,
) -> dict[str, Any]:
    """
    Execute the deterministic A2C inference loop.

    Ground truth (`gt_256`) is NEVER passed to feature extraction or the agent;
    when provided, it is used strictly post-hoc to compute per-step evaluation metrics.
    """
    prob = np.asarray(prob_256, dtype=np.float32)
    img = np.asarray(img_rgb_256, dtype=np.uint8)
    init_mask = (prob > float(threshold)).astype(np.uint8)
    mask = init_mask.copy()
    last_a = int(INITIAL_PREV_ACTION)

    raw_f0 = state_features(mask, prob, img, 0, last_a)
    obs0 = rl_obs(raw_f0)
    area0, n_c0, holes0, mean_p0 = _mask_diagnostics(mask, prob)

    steps: list[RefinementStep] = [
        RefinementStep(
            step=0,
            action_id=None,
            action_name="initial",
            action_label="Initial U-Net Mask",
            action_category="Baseline",
            action_description=f"Binary mask from U-Net probability > {threshold:.1f}.",
            prev_action_id=last_a,
            before_mask=init_mask.copy(),
            after_mask=init_mask.copy(),
            raw_features=raw_f0,
            normalized_obs=obs0,
            area_before=area0,
            area_after=area0,
            area_delta=0,
            n_components=n_c0,
            holes_pixels=holes0,
            mean_prob_inside=mean_p0,
            dice=dice1(init_mask, gt_256) if gt_256 is not None else None,
            iou=iou1(init_mask, gt_256) if gt_256 is not None else None,
            hd95=hd95_single(init_mask, gt_256) if gt_256 is not None else None,
            boundary_f1=boundary_f1(init_mask, gt_256) if gt_256 is not None else None,
        )
    ]

    actions_taken: list[int] = []
    terminated_by_stop = False

    for t in range(horizon):
        raw_f = state_features(mask, prob, img, t, last_a)
        obs = rl_obs(raw_f)
        act_pred, _ = agent.predict(obs, deterministic=True)
        a = int(act_pred)
        actions_taken.append(a)

        before = mask.copy()
        area_before = int(before.sum())
        if a == 0:
            after = before.copy()
            terminated_by_stop = True
        else:
            after = apply_action(before, prob, a)

        area_after, n_c, holes, mean_p = _mask_diagnostics(after, prob)
        meta = ACTION_DISPLAY[a]

        steps.append(
            RefinementStep(
                step=t + 1,
                action_id=a,
                action_name=meta["name"],
                action_label=meta["label"],
                action_category=meta["category"],
                action_description=meta["description"],
                prev_action_id=last_a,
                before_mask=before,
                after_mask=after.copy(),
                raw_features=raw_f,
                normalized_obs=obs,
                area_before=area_before,
                area_after=area_after,
                area_delta=area_after - area_before,
                n_components=n_c,
                holes_pixels=holes,
                mean_prob_inside=mean_p,
                dice=dice1(after, gt_256) if gt_256 is not None else None,
                iou=iou1(after, gt_256) if gt_256 is not None else None,
                hd95=hd95_single(after, gt_256) if gt_256 is not None else None,
                boundary_f1=boundary_f1(after, gt_256) if gt_256 is not None else None,
            )
        )

        mask = after
        last_a = a
        if terminated_by_stop:
            break

    return {
        "initial_mask": init_mask,
        "final_mask": mask,
        "steps": steps,
        "actions_taken": actions_taken,
        "action_names": [ACTION_NAMES[a] for a in actions_taken],
        "terminated_by_stop": terminated_by_stop,
        "num_steps": len(actions_taken),
        "mask_changed": not np.array_equal(init_mask, mask),
    }
