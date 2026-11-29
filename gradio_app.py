"""Gradio entry point for the NeuroRefine AI research demo."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import gradio as gr
import numpy as np
import pandas as pd

from config import CLASSICAL_ACTIONS, HORIZON, UNET_THRESHOLD
from metrics import evaluate_single_slice
from refine_core import load_rl_agent, run_classical_pipeline, run_rl_refinement
from sample_manager import load_matched_probability_map, load_sample_catalog
from unet_inference import (
    load_mask_from_bytes,
    load_mri_from_bytes,
    load_unet_model,
    predict_probability_map,
)
from visualizations import (
    fig_mask_overlay,
    fig_probability_heatmap,
    fig_side_by_side_comparison,
)


@lru_cache(maxsize=1)
def _catalog():
    return load_sample_catalog()


@lru_cache(maxsize=1)
def _unet():
    return load_unet_model()


@lru_cache(maxsize=1)
def _agent():
    return load_rl_agent()


def _sample_choices() -> list[str]:
    catalog = _catalog()
    if not catalog:
        return []
    return [entry["slice_label"] for entry in catalog["entries"]]


def _read_file(file_value) -> tuple[bytes, str] | None:
    if not file_value:
        return None
    path = Path(file_value)
    return path.read_bytes(), path.name


def run_pipeline(sample_label: str, mri_file, mask_file, probability_file, progress=gr.Progress()):
    catalog = _catalog()
    gt_mask = None
    matched_prob = None
    source_label = "Uploaded MRI"

    uploaded_mri = _read_file(mri_file)
    if uploaded_mri:
        img_rgb, image_meta = load_mri_from_bytes(uploaded_mri[0], uploaded_mri[1])
        if mask_file:
            mask_bytes, mask_name = _read_file(mask_file)
            gt_mask = load_mask_from_bytes(mask_bytes, mask_name)
        sample_title = uploaded_mri[1]
    else:
        if not catalog or not catalog["entries"]:
            raise gr.Error("No demo archive is available. Upload an MRI image to continue.")
        labels = _sample_choices()
        if sample_label not in labels:
            raise gr.Error("Choose a demo slice or upload an MRI image.")
        index = labels.index(sample_label)
        img_rgb = np.asarray(catalog["img"][index], dtype=np.uint8)
        gt_mask = np.asarray(catalog["gt"][index], dtype=np.uint8) if catalog["gt"] is not None else None
        if catalog["prob"] is not None:
            matched_prob = np.asarray(catalog["prob"][index], dtype=np.float32)
            source_label = "Precomputed demo probability map"
        sample_title = sample_label
        image_meta = {"original_shape": img_rgb.shape, "format": "Demo archive"}

    uploaded_probability = _read_file(probability_file)
    if uploaded_probability:
        matched_prob, source_label = load_matched_probability_map(
            uploaded_probability[0], uploaded_probability[1], img_rgb
        )

    progress(0.15, desc="Preparing probability map")
    if matched_prob is None:
        prob = predict_probability_map(_unet(), img_rgb)
        source_label = "Live Keras U-Net inference"
    else:
        prob = matched_prob

    progress(0.55, desc="Running A2C refinement")
    rl_result = run_rl_refinement(
        _agent(),
        img_rgb,
        prob,
        gt_256=gt_mask,
        horizon=HORIZON,
        threshold=UNET_THRESHOLD,
    )
    initial_mask = rl_result["initial_mask"]
    final_mask = rl_result["final_mask"]
    classical_mask = run_classical_pipeline(prob, CLASSICAL_ACTIONS)

    progress(0.85, desc="Building visual comparison")
    initial_plot = fig_mask_overlay(
        img_rgb, initial_mask, f"U-Net Initial Mask · {sample_title}", color_rgb=(59, 130, 246), gt_mask=gt_mask
    )
    final_plot = fig_mask_overlay(
        img_rgb, final_mask, f"A2C Refined Mask · {sample_title}", color_rgb=(34, 211, 238), gt_mask=gt_mask
    )
    probability_plot = fig_probability_heatmap(prob, f"Tumor Probability · {source_label}")
    comparison_plot = fig_side_by_side_comparison(
        img_rgb, initial_mask, classical_mask, final_mask, gt_mask=gt_mask
    )

    final_area = int(final_mask.sum())
    initial_area = int(initial_mask.sum())
    lines = [
        f"**Slice:** {sample_title}",
        f"**Input:** {image_meta.get('format', 'MRI')} · `{image_meta.get('original_shape', img_rgb.shape)}`",
        f"**Probability source:** {source_label}",
        f"**Mask area:** {initial_area:,} → {final_area:,} pixels",
        f"**Refinement steps:** {rl_result['num_steps']} · **Changed mask:** {'Yes' if rl_result['mask_changed'] else 'No'}",
    ]
    if gt_mask is not None:
        metrics = evaluate_single_slice(final_mask, gt_mask)
        hd95 = metrics["hd95"]
        hd95_text = f"{hd95:.2f} px" if np.isfinite(hd95) else "undefined (empty mask)"
        lines.extend(
            [
                "",
                "**Optional ground-truth comparison** (evaluation only; not used by the refinement policy):",
                f"Dice **{metrics['dice']:.3f}** · IoU **{metrics['iou']:.3f}** · Boundary F1 **{metrics['boundary_f1']:.3f}** · HD95 **{hd95_text}**",
            ]
        )

    action_rows = []
    for step in rl_result["steps"]:
        action_rows.append(
            [
                step.step,
                step.action_label,
                step.action_category,
                step.area_after,
                step.area_delta,
                step.n_components,
                step.holes_pixels,
            ]
        )
    action_table = pd.DataFrame(
        action_rows,
        columns=["Step", "Action", "Category", "Mask area", "Area change", "Components", "Hole pixels"],
    )
    progress(1.0, desc="Done")
    return initial_plot, final_plot, probability_plot, comparison_plot, "\n".join(lines), action_table


description = """### U-Net + A2C brain-tumor mask refinement
Choose a demo slice or upload an MRI image, then run the segmentation pipeline. An optional ground-truth mask is used only to report evaluation metrics after inference.

**Research demonstration only. Not validated for clinical diagnosis or treatment. Do not use for medical decisions.**"""

with gr.Blocks(title="NeuroRefine AI", theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 🧠 NeuroRefine AI")
    gr.Markdown(description)

    with gr.Row():
        with gr.Column(scale=1, min_width=280):
            sample_choices = _sample_choices()
            sample = gr.Dropdown(
                label="Demo MRI slice",
                choices=sample_choices,
                value=sample_choices[0] if sample_choices else None,
                info="Used when no MRI file is uploaded.",
            )
            mri = gr.File(
                label="Upload MRI (optional)",
                file_types=[".png", ".jpg", ".jpeg", ".tif", ".tiff", ".npy", ".npz"],
                type="filepath",
            )
            mask = gr.File(
                label="Ground-truth mask (optional)",
                file_types=[".png", ".jpg", ".jpeg", ".tif", ".tiff", ".npy", ".npz"],
                type="filepath",
                info="For uploaded MRIs; demo slices already include their ground truth.",
            )
            probability = gr.File(
                label="Matched probability map (optional)",
                file_types=[".npy", ".npz"],
                type="filepath",
            )
            run = gr.Button("Run U-Net + A2C refinement", variant="primary")

        with gr.Column(scale=2, min_width=380):
            summary = gr.Markdown("Select a demo slice or upload an MRI, then run the pipeline.")
            with gr.Tab("Initial and refined masks"):
                with gr.Row():
                    initial = gr.Plot(label="Initial U-Net mask")
                    refined = gr.Plot(label="A2C-refined mask")
            with gr.Tab("Probability and comparison"):
                probability_view = gr.Plot(label="Probability map")
                comparison = gr.Plot(label="Method comparison")
            actions = gr.Dataframe(label="A2C refinement timeline", interactive=False)

    run.click(
        fn=run_pipeline,
        inputs=[sample, mri, mask, probability],
        outputs=[initial, refined, probability_view, comparison, summary, actions],
        show_progress="full",
    )


if __name__ == "__main__":
    demo.queue(max_size=8).launch()
