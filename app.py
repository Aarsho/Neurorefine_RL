"""NeuroRefine AI — Interactive Research Application for U-Net + A2C Brain Tumor Refinement."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from config import (
    ACTION_DISPLAY,
    ACTION_NAMES,
    CLASSICAL_ACTIONS,
    CV_HISTORICAL_RESULTS,
    DEFAULT_A2C_PATH,
    DEFAULT_CONFIG_PATH,
    DEFAULT_UNET_PATH,
    FEATURE_GROUPS,
    HORIZON,
    IMG_SIZE,
    OBS_DIM,
    UNET_THRESHOLD,
    load_app_config,
)
from metrics import evaluate_single_slice
from refine_core import load_rl_agent, run_classical_pipeline, run_rl_refinement
from sample_manager import array_fingerprint, load_matched_probability_map, load_sample_catalog
from styles import inject_custom_css
from unet_inference import (
    initial_mask_from_prob,
    load_mask_from_bytes,
    load_mri_from_bytes,
    load_unet_model,
    predict_probability_map,
)
from visualizations import (
    DARK_LAYOUT,
    fig_area_comparison,
    fig_mask_overlay,
    fig_metrics_bar,
    fig_mri_image,
    fig_observation_vector,
    fig_probability_heatmap,
    fig_side_by_side_comparison,
    fig_stepwise_dice,
    render_diff_overlay,
)

st.set_page_config(
    page_title="NeuroRefine AI — RL Brain Tumor Segmentation",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner="Loading Keras U-Net segmentation model...")
def get_unet_model():
    return load_unet_model(DEFAULT_UNET_PATH)


@st.cache_resource(show_spinner="Loading Stable-Baselines3 A2C agent...")
def get_a2c_agent():
    return load_rl_agent(DEFAULT_A2C_PATH)


@st.cache_data(show_spinner=False)
def get_config():
    return load_app_config(DEFAULT_CONFIG_PATH)


@st.cache_data(show_spinner="Loading demonstration sample archive...")
def get_sample_catalog():
    return load_sample_catalog()


def _render_header() -> None:
    st.markdown(
        """
        <div class="nr-hero">
          <div class="nr-brand-row">
            <div>
              <h1 class="nr-title">NeuroRefine AI</h1>
              <div class="nr-tagline">Intelligent Reinforcement Learning for Brain Tumor Segmentation</div>
            </div>
            <span class="nr-pill">U-Net (256×256) + A2C MlpPolicy [128,128] · 34-Dim State</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_sidebar(catalog):
    """Sidebar navigation, sample/upload selector, and slice metadata."""
    with st.sidebar:
        st.markdown("### Navigation")
        page = st.radio(
            "Workspace Section",
            [
                "1. Overview / Dashboard",
                "2. Live Segmentation Demo",
                "3. Step-by-Step RL Explorer",
                "4. Performance Analysis",
                "5. Model & Research Insights",
            ],
            label_visibility="collapsed",
        )

        st.divider()
        st.markdown("### MRI Slice Source")
        source_mode = st.radio(
            "Input source",
            ["Demonstration Sample", "Upload MRI Slice"],
            horizontal=False,
        )

        img_rgb = None
        gt_mask = None
        matched_prob = None
        prob_origin = None
        slice_meta = {}
        error_msg = None

        if source_mode == "Demonstration Sample":
            if catalog is None:
                st.warning("No sample archive (`test_preds.npz` or `demo_samples.npz`) found in `samples/`.")
            else:
                entries = catalog["entries"]
                filt = st.selectbox("Filter slices", ["Tumor slices only", "All slices", "Empty slices only"])
                if filt == "Tumor slices only":
                    filtered = [e for e in entries if e["has_tumor"]]
                elif filt == "Empty slices only":
                    filtered = [e for e in entries if not e["has_tumor"]]
                else:
                    filtered = entries

                if not filtered:
                    filtered = entries

                labels = [
                    f"{e['slice_label']} {'[Tumor]' if e['has_tumor'] else '[Empty]'}"
                    for e in filtered
                ]
                chosen_pos = st.selectbox(
                    "Select MRI slice",
                    range(len(filtered)),
                    format_func=lambda idx: labels[idx],
                )
                entry = filtered[chosen_pos]
                idx = entry["index"]
                img_rgb = catalog["img"][idx]
                gt_mask = catalog["gt"][idx] if catalog["gt"] is not None else None

                use_precomputed = False
                if catalog["prob"] is not None:
                    use_precomputed = st.checkbox(
                        "Use matched precomputed U-Net prob map",
                        value=False,
                        help="Unchecked runs live Keras U-Net inference. Checked uses the verified archive probability map for exact notebook parity.",
                    )
                if use_precomputed and catalog["prob"] is not None:
                    matched_prob = catalog["prob"][idx]
                    prob_origin = "Matched archive U-Net probability map"

                slice_meta = {
                    "Case ID": entry["case_id"],
                    "Slice ID": f"Slice #{idx:03d}",
                    "Dimensions": f"{img_rgb.shape[0]} × {img_rgb.shape[1]} × {img_rgb.shape[2]}",
                    "Format": "RGB Array (LGG MRI)",
                    "Ground Truth": "Available" if gt_mask is not None else "Unavailable",
                    "GT Tumor Area": f"{int(gt_mask.sum())} px" if gt_mask is not None else "N/A",
                }
        else:
            up_mri = st.file_uploader(
                "Upload MRI Slice (.tif, .png, .jpg, .npy, .npz)",
                type=["tif", "tiff", "png", "jpg", "jpeg", "bmp", "npy", "npz"],
            )
            up_gt = st.file_uploader(
                "Optional Ground-Truth Mask",
                type=["tif", "tiff", "png", "jpg", "jpeg", "bmp", "npy", "npz"],
            )
            up_prob = st.file_uploader(
                "Optional Precomputed Prob Map (.npy / .npz)",
                type=["npy", "npz"],
            )

            if up_mri is not None:
                try:
                    img_rgb, load_meta = load_mri_from_bytes(up_mri.getvalue(), up_mri.name)
                    if up_gt is not None:
                        gt_mask = load_mask_from_bytes(up_gt.getvalue(), up_gt.name)
                    if up_prob is not None:
                        try:
                            matched_prob, prob_origin = load_matched_probability_map(
                                up_prob.getvalue(), up_prob.name, img_rgb
                            )
                        except ValueError as prob_err:
                            st.warning(str(prob_err))
                            matched_prob = None
                            prob_origin = None

                    slice_meta = {
                        "Case ID": "Custom Upload",
                        "Slice ID": up_mri.name,
                        "Original Shape": str(load_meta["original_shape"]),
                        "Processed Shape": f"{load_meta['processed_shape']}",
                        "Format": load_meta["format"],
                        "Preprocessing": f"{load_meta['interpolation']} | {load_meta['normalization']}",
                        "Ground Truth": "Available" if gt_mask is not None else "Unavailable",
                    }
                except Exception as exc:
                    error_msg = f"Invalid MRI upload: {exc}"
            else:
                st.info("Upload an MRI slice above or switch to Demonstration Sample.")

        if slice_meta:
            st.divider()
            st.markdown("### Active Slice Metadata")
            for k, v in slice_meta.items():
                st.markdown(f"**{k}:** `{v}`")

        st.divider()
        st.caption("Research demo only — not for clinical diagnosis or treatment.")

    # Reset per-slice cache whenever the active image or prob mode changes
    if img_rgb is not None:
        slice_sig = f"{array_fingerprint(img_rgb)}|{prob_origin or 'live'}"
        if st.session_state.get("active_slice_sig") != slice_sig:
            st.session_state["active_slice_sig"] = slice_sig
            st.session_state["prob_map"] = matched_prob
            st.session_state["prob_origin"] = prob_origin
            st.session_state["rl_result"] = None
            st.session_state["classical_mask"] = None

    return page, img_rgb, gt_mask, matched_prob, prob_origin, slice_meta, error_msg


def _ensure_unet_and_rl(img_rgb, gt_mask, matched_prob, prob_origin):
    """Run U-Net (unless a matched precomputed prob map was explicitly selected) and A2C RL refinement."""
    if st.session_state.get("prob_map") is None:
        if matched_prob is not None:
            prob = matched_prob
            origin = prob_origin or "Matched precomputed probability map"
        else:
            unet = get_unet_model()
            prob = predict_probability_map(unet, img_rgb)
            origin = "Live Keras U-Net inference"
        st.session_state["prob_map"] = prob
        st.session_state["prob_origin"] = origin
    else:
        prob = st.session_state["prob_map"]

    agent = get_a2c_agent()
    rl_res = run_rl_refinement(agent, img_rgb, prob, gt_256=gt_mask, horizon=HORIZON, threshold=UNET_THRESHOLD)
    clas_mask = run_classical_pipeline(prob, CLASSICAL_ACTIONS)
    st.session_state["rl_result"] = rl_res
    st.session_state["classical_mask"] = clas_mask
    return prob, rl_res, clas_mask


def render_overview_page(cfg: dict, catalog) -> None:
    st.markdown("### Research Project Overview")
    st.markdown(
        """
        <div class="nr-card">
          <h4>Reinforcement Learning–Driven Refinement of Deep Semantic Segmentation for Brain Tumor Delineation in MRI</h4>
          <p style="color:#CBD5E1; margin-bottom:0;">
            <strong>NeuroRefine AI</strong> executes a two-stage medical image segmentation pipeline on Lower-Grade Glioma (LGG)
            brain MRI slices: a trained <strong>Keras U-Net</strong> produces a dense pixel-wise tumor probability map,
            and a trained <strong>Advantage Actor-Critic (A2C)</strong> reinforcement learning agent iteratively refines
            the binary mask over up to <strong>5 deterministic steps</strong> using a 34-dimensional state representation.
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("#### End-to-End Inference Pipeline")
    st.markdown(
        """
        <div class="nr-pipeline">
          <div class="nr-pipe-node"><div class="nr-pipe-node-title">MRI Input</div><div class="nr-pipe-node-sub">256×256×3 RGB /255</div></div>
          <div class="nr-pipe-arrow">→</div>
          <div class="nr-pipe-node"><div class="nr-pipe-node-title">Keras U-Net</div><div class="nr-pipe-node-sub">Dice-loss encoder-decoder</div></div>
          <div class="nr-pipe-arrow">→</div>
          <div class="nr-pipe-node"><div class="nr-pipe-node-title">Probability Map</div><div class="nr-pipe-node-sub">256×256 ∈ [0, 1]</div></div>
          <div class="nr-pipe-arrow">→</div>
          <div class="nr-pipe-node"><div class="nr-pipe-node-title">Initial Mask</div><div class="nr-pipe-node-sub">p &gt; 0.50 binary</div></div>
          <div class="nr-pipe-arrow">→</div>
          <div class="nr-pipe-node"><div class="nr-pipe-node-title">A2C Agent</div><div class="nr-pipe-node-sub">34-dim obs · ≤ 5 steps</div></div>
          <div class="nr-pipe-arrow">→</div>
          <div class="nr-pipe-node"><div class="nr-pipe-node-title">Refined Mask</div><div class="nr-pipe-node-sub">Adaptive post-processing</div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    cards = [
        (c1, "Segmentation Model", "Keras U-Net", "256×256×3 RGB input"),
        (c2, "Refinement Model", cfg.get("algo", "A2C"), "Deterministic inference"),
        (c3, "RL Policy", cfg.get("policy", "MlpPolicy"), f"net_arch {cfg.get('net_arch', [128, 128])}"),
        (c4, "Feature Dimension", str(cfg.get("obs_dim", OBS_DIM)), "24 state + 10 prev action"),
        (c5, "Action Space", str(len(ACTION_NAMES)), "0=Stop, 1..9 mask ops"),
        (c6, "Max Steps", str(cfg.get("horizon", HORIZON)), "Early stop supported"),
    ]
    for col, lbl, val, sub in cards:
        with col:
            st.markdown(
                f"""
                <div class="nr-kpi">
                  <div class="nr-kpi-label">{lbl}</div>
                  <div class="nr-kpi-value">{val}</div>
                  <div class="nr-kpi-sub">{sub}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("<br>", unsafe_allow_html=True)
    col_l, col_r = st.columns(2)
    with col_l:
        st.markdown(
            """
            <div class="nr-card">
              <h4>Why Use Reinforcement Learning After U-Net?</h4>
              <p style="color:#CBD5E1; font-size:0.93rem;">
                A U-Net predicts pixel probabilities independently without enforcing global shape coherence.
                Common errors include jagged boundaries, internal holes, isolated false-positive fragments,
                or slight under/over-segmentation around uncertain tumor borders.
              </p>
              <p style="color:#CBD5E1; font-size:0.93rem; margin-bottom:0;">
                Fixed morphological post-processing (such as always applying <em>close + fill</em>) treats every
                slice identically and can hurt slices that need no change or need pruning. The <strong>A2C agent</strong>
                inspects mask geometry, probability statistics, and boundary uncertainty to select slice-specific
                refinement actions—or <strong>Stop</strong> when the initial mask is already optimal.
              </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col_r:
        st.markdown(
            """
            <div class="nr-card">
              <h4>Dataset & Patient-Disjoint Split</h4>
              <ul style="color:#CBD5E1; font-size:0.93rem; padding-left:1.2rem; margin-bottom:0;">
                <li><strong>Dataset:</strong> LGG MRI Segmentation (3-channel 256×256 slices: Pre-contrast, FLAIR, Post-contrast).</li>
                <li><strong>U-Net Train / Valid:</strong> 58 patients (2,098 slices) / 11 patients (435 slices).</li>
                <li><strong>RL Pool (Unseen by U-Net):</strong> 24 patients (863 slices) used for 4-fold CV &amp; final A2C training.</li>
                <li><strong>Held-Out Test Set:</strong> 17 patients (533 slices; 196 tumor, 337 empty) evaluated once.</li>
              </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("#### System Readiness")
    s1, s2, s3, s4 = st.columns(4)
    s1.metric("U-Net Model", "Ready" if DEFAULT_UNET_PATH.exists() else "Missing", DEFAULT_UNET_PATH.name)
    s2.metric("A2C Agent", "Ready" if DEFAULT_A2C_PATH.exists() else "Missing", DEFAULT_A2C_PATH.name)
    s3.metric("App Config", "Loaded" if DEFAULT_CONFIG_PATH.exists() else "Defaults", DEFAULT_CONFIG_PATH.name)
    s4.metric(
        "Demo Archive",
        f"{len(catalog['entries'])} slices" if catalog else "Not found",
        "test_preds.npz" if catalog else "Upload MRI on Page 2",
    )


def render_live_demo_page(img_rgb, gt_mask, matched_prob, prob_origin, slice_meta, error_msg) -> None:
    st.markdown("### Live Segmentation & RL Refinement Workspace")
    if error_msg:
        st.error(error_msg)
        return
    if img_rgb is None:
        st.info("Select a demonstration slice or upload an MRI image from the sidebar to begin.")
        return

    top_btn_col, top_info_col = st.columns([1.2, 2.8])
    with top_btn_col:
        run_clicked = st.button("RUN RL REFINEMENT", type="primary", use_container_width=True)
    with top_info_col:
        st.markdown(
            """
            <div style="padding:0.45rem 0.75rem; background:rgba(34,211,238,0.07); border:1px solid rgba(34,211,238,0.25); border-radius:10px; font-size:0.86rem; color:#CBD5E1;">
              Executes live U-Net inference (unless matched precomputed map is selected) → thresholds at <code>0.50</code> → runs deterministic <strong>A2C</strong> policy (max 5 steps).
            </div>
            """,
            unsafe_allow_html=True,
        )

    if run_clicked:
        try:
            with st.spinner("Running U-Net + A2C refinement pipeline..."):
                _ensure_unet_and_rl(img_rgb, gt_mask, matched_prob, prob_origin)
        except Exception as exc:
            st.error(f"Inference error: {exc}")
            return

    prob = st.session_state.get("prob_map")
    rl_res = st.session_state.get("rl_result")

    left, mid, right = st.columns(3)

    # LEFT PANEL: MRI INPUT
    with left:
        st.markdown("#### 1. MRI Input")
        ch_view = st.selectbox(
            "Display view",
            ["Composite RGB", "Channel 0 (Pre-contrast)", "Channel 1 (FLAIR)", "Channel 2 (Post-contrast)"],
            key="mri_channel_view",
        )
        if ch_view == "Composite RGB":
            disp_img = img_rgb
        else:
            ch_idx = {"Channel 0 (Pre-contrast)": 0, "Channel 1 (FLAIR)": 1, "Channel 2 (Post-contrast)": 2}[ch_view]
            ch = img_rgb[..., ch_idx]
            disp_img = ch[..., None].repeat(3, axis=-1)

        st.plotly_chart(fig_mri_image(disp_img, title=ch_view), use_container_width=True)
        st.markdown(
            f"""
            <div class="nr-card" style="font-size:0.84rem;">
              <div><strong>Dimensions:</strong> <code>{img_rgb.shape[0]}×{img_rgb.shape[1]}×{img_rgb.shape[2]}</code></div>
              <div><strong>Format:</strong> <code>{slice_meta.get('Format', 'RGB')}</code></div>
              <div><strong>Preprocessing:</strong> <code>{slice_meta.get('Preprocessing', 'RGB · INTER_NEAREST · float32 / 255.0')}</code></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # MIDDLE PANEL: U-NET PREDICTION
    with mid:
        st.markdown("#### 2. U-Net Prediction")
        if prob is None:
            st.info("Click **RUN RL REFINEMENT** above (or run U-Net only below) to generate the probability map.")
            if st.button("Run U-Net Only", use_container_width=True):
                try:
                    with st.spinner("Running Keras U-Net..."):
                        unet = get_unet_model()
                        st.session_state["prob_map"] = predict_probability_map(unet, img_rgb)
                        st.session_state["prob_origin"] = "Live Keras U-Net inference"
                        st.rerun()
                except Exception as exc:
                    st.error(f"U-Net inference failed: {exc}")
        else:
            vis_mode = st.radio(
                "U-Net visualization",
                ["Probability Heatmap", "Initial Mask (p > 0.5)", "MRI + Mask Overlay"],
                horizontal=True,
            )
            explore_thr = st.slider(
                "Exploratory visualization threshold (UI preview only)",
                min_value=0.05,
                max_value=0.95,
                value=0.50,
                step=0.05,
            )
            st.caption(
                f"Actual RL pipeline always initializes from **p > 0.50** (green contour = GT if available). "
                f"Source: `{st.session_state.get('prob_origin', 'U-Net')}`"
            )

            init_pipe_mask = initial_mask_from_prob(prob, UNET_THRESHOLD)
            explore_mask = initial_mask_from_prob(prob, explore_thr)

            if vis_mode == "Probability Heatmap":
                st.plotly_chart(fig_probability_heatmap(prob), use_container_width=True)
            elif vis_mode == "Initial Mask (p > 0.5)":
                mask_rgb = (explore_mask * 255)[..., None].repeat(3, axis=-1)
                st.plotly_chart(
                    fig_mri_image(mask_rgb, title=f"Binary Mask (thr={explore_thr:.2f})"),
                    use_container_width=True,
                )
            else:
                st.plotly_chart(
                    fig_mask_overlay(
                        img_rgb,
                        explore_mask,
                        title=f"MRI + U-Net Overlay (thr={explore_thr:.2f})",
                        color_rgb=(59, 130, 246),
                        gt_mask=gt_mask,
                    ),
                    use_container_width=True,
                )

            st.markdown(
                f"""
                <div class="nr-card" style="font-size:0.84rem;">
                  <div><strong>Max Prob:</strong> <code>{float(prob.max()):.4f}</code> · <strong>Mean Prob:</strong> <code>{float(prob.mean()):.4f}</code></div>
                  <div><strong>Pipeline Initial Area (p&gt;0.5):</strong> <code>{int(init_pipe_mask.sum()):,} px</code> | <strong>Preview Area (p&gt;{explore_thr:.2f}):</strong> <code>{int(explore_mask.sum()):,} px</code></div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # RIGHT PANEL: RL REFINEMENT
    with right:
        st.markdown("#### 3. RL Refinement (A2C)")
        if rl_res is None:
            st.info("Click **RUN RL REFINEMENT** to execute the trained A2C agent.")
        else:
            view_rl = st.radio(
                "Refinement view",
                ["Refined Mask Overlay", "Pixel Diff (Added / Removed)", "Initial vs Refined Split"],
                horizontal=True,
            )
            init_m = rl_res["initial_mask"]
            final_m = rl_res["final_mask"]

            if view_rl == "Refined Mask Overlay":
                st.plotly_chart(
                    fig_mask_overlay(
                        img_rgb,
                        final_m,
                        title="Final A2C Refined Mask (Cyan) vs GT (Green)",
                        color_rgb=(34, 211, 238),
                        gt_mask=gt_mask,
                    ),
                    use_container_width=True,
                )
            elif view_rl == "Pixel Diff (Added / Removed)":
                diff_img = render_diff_overlay(img_rgb, init_m, final_m)
                st.plotly_chart(
                    fig_mri_image(diff_img, title="Diff: Blue=Kept | Green=Added | Rose=Removed"),
                    use_container_width=True,
                )
            else:
                st.plotly_chart(
                    fig_mask_overlay(
                        img_rgb,
                        init_m,
                        title="Initial U-Net Mask (Blue)",
                        color_rgb=(59, 130, 246),
                        gt_mask=gt_mask,
                    ),
                    use_container_width=True,
                )

            seq_str = " → ".join([f"{ACTION_DISPLAY[a]['label']}" for a in rl_res["actions_taken"]])
            status_txt = "Terminated via Stop" if rl_res["terminated_by_stop"] else f"Completed {rl_res['num_steps']}/{HORIZON} steps"
            area_diff = int(final_m.sum()) - int(init_m.sum())
            st.markdown(
                f"""
                <div class="nr-card" style="font-size:0.84rem;">
                  <div><strong>Agent Status:</strong> <code>{status_txt}</code></div>
                  <div><strong>Selected Sequence:</strong> <code>{seq_str}</code></div>
                  <div><strong>Mask Area:</strong> <code>{int(init_m.sum()):,} → {int(final_m.sum()):,} px ({area_diff:+d})</code></div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_rl_explorer_page(img_rgb, gt_mask, matched_prob, prob_origin) -> None:
    st.markdown("### Step-by-Step RL Explorer")
    if img_rgb is None:
        st.info("Select or upload an MRI slice in the sidebar first.")
        return

    rl_res = st.session_state.get("rl_result")
    if rl_res is None:
        st.warning("RL refinement has not been executed for the current slice yet.")
        if st.button("RUN RL REFINEMENT NOW", type="primary"):
            _ensure_unet_and_rl(img_rgb, gt_mask, matched_prob, prob_origin)
            st.rerun()
        return

    steps = rl_res["steps"]
    st.markdown("#### 5-Step Refinement Timeline")

    tl_cols = st.columns(len(steps))
    for col, s in zip(tl_cols, steps):
        with col:
            badge_col = "#3B82F6" if s.action_id is None else ACTION_DISPLAY[s.action_id]["color"]
            dice_txt = f"Dice: {s.dice:.4f}" if s.dice is not None else f"Area: {s.area_after:,} px"
            st.markdown(
                f"""
                <div class="nr-card" style="border-top:3px solid {badge_col}; padding:0.75rem;">
                  <div style="font-size:0.75rem; color:#94A3B8;">STEP {s.step}</div>
                  <div style="font-weight:700; color:#F8FAFC; margin:0.2rem 0;">{s.action_label}</div>
                  <div style="font-size:0.76rem; color:#38BDF8;">{s.action_category}</div>
                  <div style="font-size:0.78rem; color:#CBD5E1; margin-top:0.35rem;">{dice_txt}</div>
                  <div style="font-size:0.74rem; color:#94A3B8;">Δ area: {s.area_delta:+d} px</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    selected_idx = st.slider(
        "Inspect Step Details",
        min_value=0,
        max_value=len(steps) - 1,
        value=min(1, len(steps) - 1),
        format="Step %d",
    )
    step = steps[selected_idx]

    c_before, c_after, c_diff = st.columns(3)
    with c_before:
        st.plotly_chart(
            fig_mask_overlay(img_rgb, step.before_mask, title=f"Before (Step {step.step})", color_rgb=(59, 130, 246)),
            use_container_width=True,
        )
    with c_after:
        st.plotly_chart(
            fig_mask_overlay(img_rgb, step.after_mask, title=f"After ({step.action_label})", color_rgb=(34, 211, 238)),
            use_container_width=True,
        )
    with c_diff:
        st.plotly_chart(
            fig_mri_image(
                render_diff_overlay(img_rgb, step.before_mask, step.after_mask),
                title="Pixel Change (Green=Added, Rose=Removed)",
            ),
            use_container_width=True,
        )

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Action", step.action_label, step.action_category)
    m2.metric("Mask Area", f"{step.area_after:,} px", f"{step.area_delta:+d} px")
    m3.metric("Connected Components", str(step.n_components))
    m4.metric("Interior Holes", f"{step.holes_pixels:,} px")
    m5.metric("Mean Prob Inside", f"{step.mean_prob_inside:.4f}")
    st.caption(f"**Action semantics:** {step.action_description}")

    st.divider()
    st.markdown("#### Action Space Legend (10 Discrete Actions)")
    leg_cols = st.columns(5)
    for idx in range(10):
        info = ACTION_DISPLAY[idx]
        with leg_cols[idx % 5]:
            st.markdown(
                f"""
                <div class="nr-card" style="padding:0.65rem 0.75rem; border-left:3px solid {info['color']};">
                  <div style="font-size:0.75rem; color:#94A3B8;">Action {idx} · {info['category']}</div>
                  <div style="font-weight:600; color:#F8FAFC;">{info['label']}</div>
                  <div style="font-size:0.76rem; color:#CBD5E1; margin-top:0.2rem;">{info['description']}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.divider()
    st.markdown("#### 34-Dimensional Observation Vector Explorer")
    st.caption(
        "These 24 handcrafted state descriptors + 10 previous-action indicators are normalized by `rl_obs()` "
        "and clipped to `[-5, 5]` before passing to the A2C `MlpPolicy`."
    )

    obs_step_idx = st.selectbox(
        "Select state vector observed at step",
        range(len(steps)),
        index=selected_idx,
        format_func=lambda i: f"Before Step {i + 1} (last_a={ACTION_NAMES[steps[i].prev_action_id]})"
        if i > 0
        else "Step 0 Initial State (last_a=stop)",
    )
    obs_step = steps[obs_step_idx]
    all_labels = [name for _, items in FEATURE_GROUPS for _, name, _ in items]
    st.plotly_chart(fig_observation_vector(obs_step.normalized_obs, all_labels), use_container_width=True)

    for group_title, items in FEATURE_GROUPS:
        with st.expander(group_title, expanded=(group_title.startswith("1.") or group_title.startswith("2."))):
            rows = []
            for f_idx, f_name, f_desc in items:
                rows.append(
                    {
                        "Index": f_idx,
                        "Feature": f_name,
                        "Raw state_features()": round(float(obs_step.raw_features[f_idx]), 6),
                        "Normalized rl_obs()": round(float(obs_step.normalized_obs[f_idx]), 6),
                        "Description": f_desc,
                    }
                )
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


def render_performance_page(img_rgb, gt_mask, matched_prob, prob_origin) -> None:
    st.markdown("### Performance Analysis & Method Comparison")
    if img_rgb is None:
        st.info("Select or upload an MRI slice in the sidebar first.")
        return

    rl_res = st.session_state.get("rl_result")
    prob = st.session_state.get("prob_map")
    clas_mask = st.session_state.get("classical_mask")

    if rl_res is None or prob is None or clas_mask is None:
        st.warning("Run the pipeline first to compare U-Net, Classical (`close + fill`), and A2C refinement.")
        if st.button("RUN COMPARISON PIPELINE", type="primary"):
            prob, rl_res, clas_mask = _ensure_unet_and_rl(img_rgb, gt_mask, matched_prob, prob_origin)
            st.rerun()
        return

    base_mask = rl_res["initial_mask"]
    rl_mask = rl_res["final_mask"]

    st.plotly_chart(
        fig_side_by_side_comparison(img_rgb, base_mask, clas_mask, rl_mask, gt_mask=gt_mask),
        use_container_width=True,
    )

    area_map = {
        "U-Net (p>0.5)": int(base_mask.sum()),
        "Classical (close+fill)": int(clas_mask.sum()),
        "A2C Refined": int(rl_mask.sum()),
    }
    if gt_mask is not None:
        area_map["Ground Truth"] = int((gt_mask > 0).sum())

    if gt_mask is None:
        st.warning("Ground truth unavailable — evaluation metrics cannot be calculated.")
        st.plotly_chart(fig_area_comparison(area_map), use_container_width=True)
        return

    m_base = evaluate_single_slice(base_mask, gt_mask)
    m_clas = evaluate_single_slice(clas_mask, gt_mask)
    m_rl = evaluate_single_slice(rl_mask, gt_mask)
    methods_dict = {
        "U-Net (p>0.5)": m_base,
        "Classical (close+fill)": m_clas,
        "A2C Refined": m_rl,
    }

    if m_base["is_empty_gt"]:
        st.info(
            "This slice has an empty ground-truth mask (no tumor). "
            "False-positive status indicates whether any foreground pixels were predicted."
        )

    table_rows = []
    for name, m in methods_dict.items():
        table_rows.append(
            {
                "Method": name,
                "Dice": round(m["dice"], 4),
                "IoU": round(m["iou"], 4),
                "HD95 (px)": round(m["hd95"], 3) if pd.notna(m["hd95"]) else "NaN",
                "Boundary F1 (tol=2px)": round(m["boundary_f1"], 4),
                "Mask Area (px)": m["pred_area"],
                "Empty-Slice FP": (
                    "Yes (FP)" if m["false_positive_on_empty"] else "No (Clean)"
                )
                if m["is_empty_gt"]
                else "N/A (Tumor Slice)",
            }
        )
    st.dataframe(pd.DataFrame(table_rows), use_container_width=True, hide_index=True)

    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(fig_metrics_bar(methods_dict), use_container_width=True)
    with c2:
        st.plotly_chart(fig_area_comparison(area_map), use_container_width=True)

    # HD95 comparison + Step-wise Dice progression
    c3, c4 = st.columns(2)
    with c3:
        hd_vals = [m_base["hd95"], m_clas["hd95"], m_rl["hd95"]]
        if any(pd.notna(v) for v in hd_vals):
            fig_hd = go.Figure(
                go.Bar(
                    x=list(methods_dict.keys()),
                    y=[0.0 if pd.isna(v) else float(v) for v in hd_vals],
                    marker_color=["#3B82F6", "#A78BFA", "#22D3EE"],
                    text=["NaN" if pd.isna(v) else f"{v:.2f} px" for v in hd_vals],
                    textposition="outside",
                )
            )
            fig_hd.update_layout(title="Hausdorff Distance 95 (Lower is Better)", yaxis_title="HD95 (pixels)", height=320, **DARK_LAYOUT)
            st.plotly_chart(fig_hd, use_container_width=True)
        else:
            st.info("HD95 is undefined (NaN) because either prediction or ground truth is empty.")
    with c4:
        st.plotly_chart(fig_stepwise_dice(rl_res["steps"]), use_container_width=True)


def render_research_insights_page(cfg: dict) -> None:
    st.markdown("### Model & Research Insights")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown(
            """
            <div class="nr-card">
              <h4>Problem Statement</h4>
              <p style="color:#CBD5E1; font-size:0.92rem;">
                While U-Net achieves strong baseline localization on LGG brain MRI slices, its thresholded binary
                masks frequently exhibit:
              </p>
              <ul style="color:#CBD5E1; font-size:0.92rem; margin-bottom:0;">
                <li>Irregular or jagged tumor boundaries</li>
                <li>Small disconnected false-positive regions</li>
                <li>Interior holes inside segmented lesions</li>
                <li>Localized over-segmentation or under-segmentation</li>
              </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown(
            """
            <div class="nr-card">
              <h4>Why Reinforcement Learning?</h4>
              <p style="color:#CBD5E1; font-size:0.92rem;">
                Different MRI slices exhibit different error modes. A fixed heuristic (such as always running
                <code>close + fill</code>) cannot decide when to grow uncertain borders, prune low-confidence edges,
                remove isolated specks, or leave an accurate prediction untouched.
              </p>
              <p style="color:#CBD5E1; font-size:0.92rem; margin-bottom:0;">
                Formulating refinement as a 5-step Markov Decision Process over 34 engineered state features lets
                <strong>A2C</strong> adaptively sequence operations per slice.
              </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("#### Feature-Based RL Cross-Validation Results (Out-of-Fold, 24 RL Patients)")
    st.caption(
        "Important: These are 4-fold patient-grouped out-of-fold cross-validation results on the 24 RL patients "
        "(NOT final held-out test results). Final A2C was selected for having the safest RL profile: "
        "21/24 patients improved and only 2/24 hurt."
    )
    cv_df = pd.DataFrame(CV_HISTORICAL_RESULTS)
    cv_df.columns = ["Method", "Tumor Dice", "Gain vs Baseline", "HD95 (px)", "Patients Improved", "Patients Hurt"]
    st.dataframe(cv_df, use_container_width=True, hide_index=True)

    st.markdown("#### Final Held-Out Test Set Results (17 Unseen Patients, 533 Slices)")
    heldout = cfg.get("heldout_test_results", [])
    summary = cfg.get("heldout_test_patient_summary", {})
    if not heldout:
        st.info("Held-out test results not found in `app_config.json`.")
    else:
        st.caption("Evaluated once on the held-out test split exported in `app_config.json`.")
        test_df = pd.DataFrame(heldout).rename(
            columns={
                "method": "Method",
                "n_tumor_slices": "Tumor Slices",
                "dice_tumor": "Tumor Dice",
                "iou_tumor": "Tumor IoU",
                "hd95_tumor": "HD95 (px)",
                "n_empty_slices": "Empty Slices",
                "false_pos_rate_empty": "Empty-Slice FPR",
            }
        )
        for c in ("Tumor Dice", "Tumor IoU", "HD95 (px)", "Empty-Slice FPR"):
            if c in test_df.columns:
                test_df[c] = test_df[c].map(lambda v: round(float(v), 4))
        st.dataframe(test_df, use_container_width=True, hide_index=True)

        if summary:
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Held-Out Patients", str(summary.get("n_patients", 17)))
            k2.metric("Improved / Hurt", f"{summary.get('patients_improved', 0)} / {summary.get('patients_hurt', 0)}")
            k3.metric("Mean Patient Dice Gain", f"{summary.get('mean_per_patient_gain', 0.0):+.4f}")
            k4.metric("Wilcoxon p-value", f"{summary.get('wilcoxon_p', 0.0):.4f}")

    st.markdown(
        """
        <div class="nr-card">
          <h4>Honest Limitations &amp; Error Analysis</h4>
          <ul style="color:#CBD5E1; font-size:0.91rem; margin-bottom:0;">
            <li><strong>Missed detections cannot be recovered:</strong> In notebook error analysis on the 24 RL patients,
            59 tumor slices had completely empty U-Net masks (47.2% of total Dice loss), with median max U-Net probability
            0.000 inside the tumor—morphological actions on an empty mask cannot create detections from zero signal.</li>
            <li><strong>Generalization gap from CV to held-out test:</strong> On the 17 held-out test patients, final A2C improved
            mean tumor Dice from <code>0.5404</code> to <code>0.5456</code> (+0.0052) and reduced HD95 from <code>16.2462</code> to
            <code>15.9048</code> px, with 8/17 patients improved and 6/17 hurt (Wilcoxon <code>p = 0.7764</code>).</li>
            <li><strong>Policy behavior &amp; horizon usage:</strong> On held-out test evaluation, the final A2C policy used all
            5 steps (<code>stop_first_rate = 0.0</code>, <code>mean_steps = 5.0</code>), whereas greedy oracle upper bound is <code>0.5814</code>.</li>
          </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="nr-disclaimer">
          <strong>Research Disclaimer:</strong> This application is an educational and research demonstration.
          It is not intended for clinical diagnosis or treatment.
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    inject_custom_css()
    cfg = get_config()
    catalog = get_sample_catalog()

    page, img_rgb, gt_mask, matched_prob, prob_origin, slice_meta, error_msg = _render_sidebar(catalog)
    _render_header()

    if page.startswith("1."):
        render_overview_page(cfg, catalog)
    elif page.startswith("2."):
        render_live_demo_page(img_rgb, gt_mask, matched_prob, prob_origin, slice_meta, error_msg)
    elif page.startswith("3."):
        render_rl_explorer_page(img_rgb, gt_mask, matched_prob, prob_origin)
    elif page.startswith("4."):
        render_performance_page(img_rgb, gt_mask, matched_prob, prob_origin)
    else:
        render_research_insights_page(cfg)


if __name__ == "__main__":
    main()
