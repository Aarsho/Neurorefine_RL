"""Interactive Plotly and image-overlay visualizations for NeuroRefine AI."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from refine_core import RefinementStep

DARK_LAYOUT = dict(
    paper_bgcolor="rgba(14,21,37,0)",
    plot_bgcolor="rgba(10,16,30,0.85)",
    font=dict(color="#E2E8F0", family="Inter, sans-serif", size=12),
    margin=dict(l=14, r=14, t=38, b=14),
)


def _contours_overlay(
    img_rgb: np.ndarray,
    mask: np.ndarray | None = None,
    color_rgb: tuple[int, int, int] = (34, 211, 238),
    gt_mask: np.ndarray | None = None,
    gt_color_rgb: tuple[int, int, int] = (16, 185, 129),
    fill_alpha: float = 0.25,
) -> np.ndarray:
    """Render semi-transparent fill + crisp 1.5px contour on an RGB uint8 MRI slice."""
    canvas = img_rgb.copy().astype(np.float32)

    if mask is not None and mask.any():
        m = mask > 0
        tint = np.array(color_rgb, dtype=np.float32)
        canvas[m] = (1.0 - fill_alpha) * canvas[m] + fill_alpha * tint
        contours, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        out_u8 = np.clip(canvas, 0, 255).astype(np.uint8)
        cv2.drawContours(out_u8, contours, -1, color_rgb, 1)
        canvas = out_u8.astype(np.float32)

    if gt_mask is not None and gt_mask.any():
        g = (gt_mask > 0).astype(np.uint8)
        contours_gt, _ = cv2.findContours(g, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        out_u8 = np.clip(canvas, 0, 255).astype(np.uint8)
        cv2.drawContours(out_u8, contours_gt, -1, gt_color_rgb, 1)
        return out_u8

    return np.clip(canvas, 0, 255).astype(np.uint8)


def render_diff_overlay(img_rgb: np.ndarray, before_mask: np.ndarray, after_mask: np.ndarray) -> np.ndarray:
    """Visualize pixel changes: unchanged (blue), added (cyan/green), removed (rose)."""
    b = before_mask > 0
    a = after_mask > 0
    kept = b & a
    added = (~b) & a
    removed = b & (~a)

    canvas = img_rgb.copy().astype(np.float32)
    if kept.any():
        canvas[kept] = 0.68 * canvas[kept] + 0.32 * np.array([59, 130, 246], dtype=np.float32)
    if added.any():
        canvas[added] = 0.45 * canvas[added] + 0.55 * np.array([16, 185, 129], dtype=np.float32)
    if removed.any():
        canvas[removed] = 0.45 * canvas[removed] + 0.55 * np.array([251, 113, 133], dtype=np.float32)
    return np.clip(canvas, 0, 255).astype(np.uint8)


def fig_mri_image(img_rgb: np.ndarray, title: str = "MRI Slice") -> go.Figure:
    """Interactive Plotly MRI viewer."""
    fig = go.Figure(go.Image(z=img_rgb))
    fig.update_layout(
        title=dict(text=title, x=0.5, font=dict(size=13, color="#F1F5F9")),
        xaxis=dict(showticklabels=False, showgrid=False, zeroline=False),
        yaxis=dict(showticklabels=False, showgrid=False, zeroline=False),
        height=340,
        **DARK_LAYOUT,
    )
    return fig


def fig_probability_heatmap(prob: np.ndarray, title: str = "U-Net Tumor Probability Map") -> go.Figure:
    """Interactive Plotly probability heatmap in [0, 1]."""
    fig = go.Figure(
        go.Heatmap(
            z=prob[::-1],
            zmin=0.0,
            zmax=1.0,
            colorscale="Turbo",
            colorbar=dict(title="P(tumor)", tickfont=dict(size=10)),
            hovertemplate="x: %{x}, y: %{y}<br>prob: %{z:.3f}<extra></extra>",
        )
    )
    fig.update_layout(
        title=dict(text=title, x=0.5, font=dict(size=13, color="#F1F5F9")),
        xaxis=dict(showticklabels=False, showgrid=False, scaleanchor="y"),
        yaxis=dict(showticklabels=False, showgrid=False),
        height=340,
        **DARK_LAYOUT,
    )
    return fig


def fig_mask_overlay(
    img_rgb: np.ndarray,
    mask: np.ndarray,
    title: str,
    color_rgb: tuple[int, int, int] = (34, 211, 238),
    gt_mask: np.ndarray | None = None,
) -> go.Figure:
    """Interactive Plotly MRI + segmentation mask overlay."""
    overlay = _contours_overlay(img_rgb, mask=mask, color_rgb=color_rgb, gt_mask=gt_mask)
    return fig_mri_image(overlay, title=title)


def fig_side_by_side_comparison(
    img_rgb: np.ndarray,
    base_mask: np.ndarray,
    classical_mask: np.ndarray,
    rl_mask: np.ndarray,
    gt_mask: np.ndarray | None = None,
) -> go.Figure:
    """Side-by-side 3- or 4-panel visual comparison."""
    panels = [
        ("1. U-Net (p > 0.5)", _contours_overlay(img_rgb, base_mask, (59, 130, 246), gt_mask)),
        ("2. Classical (close+fill)", _contours_overlay(img_rgb, classical_mask, (167, 139, 250), gt_mask)),
        ("3. A2C Refined", _contours_overlay(img_rgb, rl_mask, (34, 211, 238), gt_mask)),
    ]
    if gt_mask is not None:
        panels.append(("4. Ground Truth", _contours_overlay(img_rgb, gt_mask, (16, 185, 129))))

    fig = make_subplots(rows=1, cols=len(panels), subplot_titles=[p[0] for p in panels], horizontal_spacing=0.03)
    for col_idx, (_, img) in enumerate(panels, start=1):
        fig.add_trace(go.Image(z=img), row=1, col=col_idx)
        fig.update_xaxes(showticklabels=False, showgrid=False, row=1, col=col_idx)
        fig.update_yaxes(showticklabels=False, showgrid=False, row=1, col=col_idx)

    fig.update_layout(height=320, **DARK_LAYOUT)
    return fig


def fig_metrics_bar(metrics_by_method: dict[str, dict[str, Any]]) -> go.Figure:
    """Grouped Plotly bar chart comparing Dice, IoU, and Boundary F1 across methods."""
    methods = list(metrics_by_method.keys())
    metric_keys = [("dice", "Dice"), ("iou", "IoU"), ("boundary_f1", "Boundary F1")]
    colors = ["#3B82F6", "#A78BFA", "#22D3EE"]

    fig = go.Figure()
    for (mkey, mlabel), col in zip(metric_keys, colors):
        fig.add_trace(
            go.Bar(
                name=mlabel,
                x=methods,
                y=[metrics_by_method[m][mkey] for m in methods],
                marker_color=col,
                text=[f"{metrics_by_method[m][mkey]:.3f}" for m in methods],
                textposition="outside",
            )
        )
    fig.update_layout(
        title="Overlap & Boundary Metrics (Higher is Better)",
        barmode="group",
        yaxis=dict(range=[0, 1.12], title="Score"),
        height=340,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0.0),
        **DARK_LAYOUT,
    )
    return fig


def fig_area_comparison(area_by_method: dict[str, int]) -> go.Figure:
    """Bar chart comparing predicted mask area (pixels) across methods (and GT if available)."""
    methods = list(area_by_method.keys())
    vals = [area_by_method[m] for m in methods]
    palette = ["#3B82F6", "#A78BFA", "#22D3EE", "#10B981"][: len(methods)]

    fig = go.Figure(
        go.Bar(
            x=methods,
            y=vals,
            marker_color=palette,
            text=[f"{v:,} px" for v in vals],
            textposition="outside",
        )
    )
    fig.update_layout(
        title="Mask Area Comparison (pixels at 256×256)",
        yaxis=dict(title="Area (pixels)"),
        height=340,
        **DARK_LAYOUT,
    )
    return fig


def fig_stepwise_dice(steps: list[RefinementStep]) -> go.Figure:
    """Plot Dice progression across RL steps (call only when GT is available)."""
    xs = [f"Step {s.step}\n({s.action_name})" for s in steps]
    ys = [s.dice for s in steps]
    fig = go.Figure(
        go.Scatter(
            x=xs,
            y=ys,
            mode="lines+markers+text",
            line=dict(color="#22D3EE", width=3),
            marker=dict(size=10, color="#8B5CF6", line=dict(color="#F8FAFC", width=1.5)),
            text=[f"{v:.4f}" if v is not None else "" for v in ys],
            textposition="top center",
        )
    )
    fig.update_layout(
        title="Step-Wise Dice Progression During RL Rollout",
        yaxis=dict(title="Dice Coefficient", range=[max(0.0, min(ys) - 0.05), min(1.05, max(ys) + 0.06)]),
        height=320,
        **DARK_LAYOUT,
    )
    return fig


def fig_observation_vector(obs: np.ndarray, labels: list[str]) -> go.Figure:
    """Horizontal/vertical bar chart of the 34-dim normalized observation vector."""
    colors = ["#22D3EE" if v >= 0 else "#FB7185" for v in obs]
    fig = go.Figure(
        go.Bar(
            x=labels,
            y=obs,
            marker_color=colors,
            hovertemplate="%{x}<br>normalized value: %{y:.4f}<extra></extra>",
        )
    )
    fig.update_layout(
        title="34-Dimensional Normalized Observation Vector rl_obs(state_features)",
        yaxis=dict(title="Clipped Value [-5, 5]", range=[-5.2, 5.2]),
        xaxis=dict(tickangle=-45, tickfont=dict(size=9)),
        height=340,
        **DARK_LAYOUT,
    )
    return fig
