---
title: NeuroRefine AI
emoji: 🧠
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
startup_duration_timeout: 1h
---

# NeuroRefine AI

Research demonstration for U-Net brain-tumor segmentation with A2C-based mask refinement.

This Space includes a 10-slice demo archive. Users can also upload a supported MRI slice through the app.

## Scope

Educational and research use only. This software is not validated for clinical diagnosis or treatment. It must not be used to make medical decisions.

## Deployment

The app is configured as a Hugging Face Docker Space. Its Dockerfile installs CPU-only PyTorch, TensorFlow CPU, and the pinned Python dependencies; the container serves Streamlit on port 7860. The model files are included under `models/`, and the compact demo data is in `samples/demo_samples.npz`.

For local Docker preview:

```sh
docker build -t neurorefine-ai .
docker run --rm -p 7860:7860 neurorefine-ai
```

## Project details

See `PROJECT_README.md` for the original setup notes and research pipeline description.
