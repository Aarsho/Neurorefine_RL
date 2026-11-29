---
title: NeuroRefine AI
emoji: 🧠
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 6.31.0
app_file: gradio_app.py
python_version: 3.12
---

# NeuroRefine AI

Research demonstration for U-Net brain-tumor segmentation with A2C-based mask refinement.

This Space includes a 10-slice demo archive. Users can also upload a supported MRI slice through the app.

## Scope

Educational and research use only. This software is not validated for clinical diagnosis or treatment. It must not be used to make medical decisions.

## Deployment

The Space uses the Gradio entry point `gradio_app.py`. It loads the included U-Net and A2C model files from `models/` and the compact demo archive from `samples/demo_samples.npz`.

Hugging Face free personal accounts can host Gradio apps on ZeroGPU when the account is eligible. This app runs its included models on CPU; ZeroGPU is used as the free Space tier.

For local Streamlit preview:

```sh
pip install -r requirements.txt
streamlit run app.py
```

## Project details

See `PROJECT_README.md` for the original setup notes and research pipeline description.
