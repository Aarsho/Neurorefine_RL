"""Configuration, constants, and metadata for NeuroRefine AI."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = Path(os.environ.get("NEUROREFINE_MODELS_DIR", BASE_DIR / "models"))
SAMPLES_DIR = Path(os.environ.get("NEUROREFINE_SAMPLES_DIR", BASE_DIR / "samples"))

DEFAULT_UNET_PATH = MODELS_DIR / "unet_final.keras"
DEFAULT_A2C_PATH = MODELS_DIR / "a2c_features.zip"
DEFAULT_CONFIG_PATH = MODELS_DIR / "app_config.json"

IMG_SIZE: tuple[int, int] = (256, 256)
UNET_THRESHOLD: float = 0.5
HORIZON: int = 5
MIN_AREA: int = 20
OBS_DIM: int = 34
OBS_CLIP: tuple[float, float] = (-5.0, 5.0)
INITIAL_PREV_ACTION: int = 0

ACTION_NAMES: list[str] = [
    "stop",
    "dilate",
    "erode",
    "open",
    "close",
    "fill_holes",
    "remove_small",
    "keep_largest",
    "grow_uncertain",
    "prune_low_conf",
]

ACTION_DISPLAY: dict[int, dict[str, str]] = {
    0: {
        "name": "stop",
        "label": "Stop",
        "category": "Termination",
        "color": "#94A3B8",
        "description": "Terminate refinement immediately and keep the current mask unchanged.",
    },
    1: {
        "name": "dilate",
        "label": "Dilate",
        "category": "Mask expansion",
        "color": "#38BDF8",
        "description": "Expand foreground mask outward by a 3x3 structuring element.",
    },
    2: {
        "name": "erode",
        "label": "Erode",
        "category": "Mask reduction",
        "color": "#FB7185",
        "description": "Shrink foreground mask inward by a 3x3 structuring element.",
    },
    3: {
        "name": "open",
        "label": "Open",
        "category": "Morphological refinement",
        "color": "#A78BFA",
        "description": "Morphological opening (3x3 erosion then dilation) to remove thin spurs/noise.",
    },
    4: {
        "name": "close",
        "label": "Close",
        "category": "Morphological refinement",
        "color": "#818CF8",
        "description": "Morphological closing (3x3 dilation then erosion) to bridge small gaps.",
    },
    5: {
        "name": "fill_holes",
        "label": "Fill holes",
        "category": "Morphological refinement",
        "color": "#60A5FA",
        "description": "Fill enclosed interior background holes inside foreground components.",
    },
    6: {
        "name": "remove_small",
        "label": "Remove small components",
        "category": "Mask reduction",
        "color": "#F472B6",
        "description": f"Remove 8-connected components with area < {MIN_AREA} pixels.",
    },
    7: {
        "name": "keep_largest",
        "label": "Keep largest component",
        "category": "Mask reduction",
        "color": "#F59E0B",
        "description": "Retain only the single largest 8-connected foreground component.",
    },
    8: {
        "name": "grow_uncertain",
        "label": "Grow uncertain",
        "category": "Mask expansion",
        "color": "#22D3EE",
        "description": "Expand into 3x3 neighboring pixels where U-Net probability > 0.3.",
    },
    9: {
        "name": "prune_low_conf",
        "label": "Prune low confidence",
        "category": "Mask reduction",
        "color": "#F97316",
        "description": "Remove mask pixels where U-Net probability < 0.7.",
    },
}

CLASSICAL_ACTIONS: list[int] = [4, 5]  # close + fill_holes

FEATURE_GROUPS: list[tuple[str, list[tuple[int, str, str]]]] = [
    (
        "1. Mask geometry",
        [
            (0, "step_frac", "Normalized step index (t / HORIZON)"),
            (1, "log1p_area", "Log-scaled mask area (log1p(A); /10 in obs)"),
            (2, "area_fraction", "Foreground fraction of 256x256 slice (A / 65536)"),
            (3, "n_components", "8-connected component count (log1p in obs)"),
            (4, "largest_comp_frac", "Area fraction of largest connected component"),
            (5, "n_small_components", f"Components with area < {MIN_AREA} px (log1p in obs)"),
            (6, "hole_area_ratio", "Enclosed hole pixels divided by (A + 1) (log1p in obs)"),
        ],
    ),
    (
        "2. Probability statistics",
        [
            (7, "prob_inside_mean", "Mean U-Net probability inside current mask"),
            (8, "prob_inside_min", "Minimum U-Net probability inside current mask"),
            (9, "prob_ring_mean", "Mean U-Net probability in 2-px boundary ring"),
            (10, "prob_outside_max", "Maximum U-Net probability outside mask"),
        ],
    ),
    (
        "3. Threshold-based statistics",
        [
            (11, "rel_log_area_p01", "log1p(area[p > 0.1]) - log1p(A) (/5 in obs)"),
            (12, "rel_log_area_p03", "log1p(area[p > 0.3]) - log1p(A) (/5 in obs)"),
            (13, "rel_log_area_p05", "log1p(area[p > 0.5]) - log1p(A) (/5 in obs)"),
            (14, "rel_log_area_p07", "log1p(area[p > 0.7]) - log1p(A) (/5 in obs)"),
            (15, "rel_log_area_p09", "log1p(area[p > 0.9]) - log1p(A) (/5 in obs)"),
        ],
    ),
    (
        "4. Boundary and uncertainty statistics",
        [
            (16, "uncertain_ring_ratio", "Ring pixels with p > 0.3 normalized by (A + 1) (log1p in obs)"),
            (17, "low_conf_inside_ratio", "Inside pixels with p < 0.7 normalized by (A + 1) (log1p in obs)"),
        ],
    ),
    (
        "5. MRI intensity statistics",
        [
            (18, "mri_ch0_inside_mean", "Channel 0 (Pre-contrast) mean intensity inside mask"),
            (19, "mri_ch0_ring_mean", "Channel 0 (Pre-contrast) mean intensity in ring"),
            (20, "mri_ch1_inside_mean", "Channel 1 (FLAIR) mean intensity inside mask"),
            (21, "mri_ch1_ring_mean", "Channel 1 (FLAIR) mean intensity in ring"),
            (22, "mri_ch2_inside_mean", "Channel 2 (Post-contrast) mean intensity inside mask"),
            (23, "mri_ch2_ring_mean", "Channel 2 (Post-contrast) mean intensity in ring"),
        ],
    ),
    (
        "6. Previous-action encoding",
        [
            (24 + i, f"prev_action_{name}", f"One-hot indicator for previous action '{name}'")
            for i, name in enumerate(ACTION_NAMES)
        ],
    ),
]

# Historical out-of-fold CV results across 24 RL patients (Step 3, rl_refinement_colab_(4).ipynb)
CV_HISTORICAL_RESULTS: list[dict[str, Any]] = [
    {"method": "Baseline U-Net", "tumor_dice": 0.5952, "gain": 0.0, "hd95": 13.1429, "patients_improved": "—", "patients_hurt": "—"},
    {"method": "Fixed close + fill", "tumor_dice": 0.5973, "gain": 0.0021, "hd95": 13.2163, "patients_improved": "19/24", "patients_hurt": "4/24"},
    {"method": "Supervised selector", "tumor_dice": 0.6120, "gain": 0.0168, "hd95": 11.9981, "patients_improved": "18/24", "patients_hurt": "6/24"},
    {"method": "RL A2C", "tumor_dice": 0.6046, "gain": 0.0094, "hd95": 12.8395, "patients_improved": "21/24", "patients_hurt": "2/24"},
    {"method": "RL PPO", "tumor_dice": 0.6064, "gain": 0.0112, "hd95": 12.6930, "patients_improved": "11/24", "patients_hurt": "10/24"},
    {"method": "Greedy oracle", "tumor_dice": 0.6447, "gain": 0.0495, "hd95": 10.6698, "patients_improved": "24/24", "patients_hurt": "0/24"},
]


def load_app_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load app_config.json if present, falling back to verified defaults."""
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    if path.exists():
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    return {
        "img_size": list(IMG_SIZE),
        "unet_threshold": UNET_THRESHOLD,
        "horizon": HORIZON,
        "min_area": MIN_AREA,
        "obs_dim": OBS_DIM,
        "obs_clip": list(OBS_CLIP),
        "initial_prev_action": INITIAL_PREV_ACTION,
        "action_names": list(ACTION_NAMES),
        "algo": "A2C",
        "policy": "MlpPolicy",
        "net_arch": [128, 128],
        "best_classical_pipeline": "close+fill",
        "classical_actions": list(CLASSICAL_ACTIONS),
        "heldout_test_results": [],
        "heldout_test_patient_summary": {},
    }
