# NeuroRefine AI

**Intelligent Reinforcement Learning for Brain Tumor Segmentation**

Research demonstration application for:
> *"Reinforcement Learning–Driven Refinement of Deep Semantic Segmentation for Brain Tumor Delineation in MRI."*

## Pipeline Architecture

`MRI Input (256×256×3) → Keras U-Net → Probability Map → Initial Binary Mask (p > 0.5) → A2C Agent (MlpPolicy [128,128], 34-dim state, ≤5 steps) → Refined Segmentation Mask`

## Project Structure

```
neurorefine_ai/
├── app.py                  # 5-page Streamlit UI (NeuroRefine AI)
├── config.py               # Constants, action/feature metadata, app_config.json loader
├── unet_inference.py       # Exact MRI preprocessing & Keras U-Net inference
├── refine_core.py          # Exact 34-dim state_features(), rl_obs(), apply_action(), A2C rollout
├── metrics.py              # Exact Dice, IoU, HD95, Boundary F1, batch/slice evaluators
├── sample_manager.py       # Sample archive loader & matched probability-map verification
├── visualizations.py       # Interactive Plotly figures & MRI mask/diff overlays
├── styles.py               # Dark medical-AI CSS theme
├── validate_parity.py      # Phase 7 end-to-end & 533-slice notebook parity validator
├── requirements.txt        # Pinned compatible dependencies (Python 3.10–3.12 / HF Spaces)
├── .streamlit/config.toml  # Dark theme & upload configuration
├── models/
│   ├── unet_final.keras
│   ├── a2c_features.zip
│   └── app_config.json
└── samples/
    └── test_preds.npz      # (or demo_samples.npz for lightweight cloud deployment)
```

---

## Option 1: Local Setup on Windows (`D:\neurorefine_ai`)

Recommended Python version: **Python 3.11 or 3.12** (keeping cache & venv on `D:\` so `C:\` stays free).

```powershell
cd D:\neurorefine_ai
mkdir D:\pip_cache, D:\temp -Force
$env:PIP_CACHE_DIR="D:\pip_cache"
$env:TMP="D:\temp"
$env:TEMP="D:\temp"

py -3.11 -m venv D:\neurorefine_ai\venv
D:\neurorefine_ai\venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 1. Run Phase 7 parity & backend validation
python validate_parity.py

# 2. Launch the Streamlit application
streamlit run app.py
```

---

## Option 2: Public Demo via Google Colab + Cloudflare Tunnel

Best for quick live demos using your existing Google Drive files without uploading models anywhere else.
**Note:** The public URL remains active **only while the Colab cell/session stays running**.

```python
# In Google Colab:
from google.colab import drive
drive.mount('/content/drive')

!pip -q install streamlit plotly gymnasium stable-baselines3
!wget -q https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -O /usr/local/bin/cloudflared
!chmod +x /usr/local/bin/cloudflared

# Upload neurorefine_ai/*.py and .streamlit/ to /content/neurorefine_ai, then point to Drive:
import os, subprocess, time
os.environ['NEUROREFINE_MODELS_DIR'] = '/content/drive/MyDrive/brain_rl/rl_outputs/models'  # place unet_final.keras here too
os.environ['NEUROREFINE_SAMPLES_DIR'] = '/content/drive/MyDrive/brain_rl'

# Optional: validate exact parity first
!python /content/neurorefine_ai/validate_parity.py

# Start Streamlit + Cloudflare Tunnel
subprocess.Popen(['streamlit', 'run', '/content/neurorefine_ai/app.py', '--server.port', '8501', '--server.headless', 'true'])
time.sleep(5)
!cloudflared tunnel --url http://localhost:8501
```

---

## Option 3: Permanent Public Deployment on Hugging Face Spaces (Recommended for Sharing)

Hugging Face Spaces provides a persistent public URL on a free **CPU Basic (2 vCPU, 16 GB RAM, 50 GB disk)** Space without requiring viewers to install Python or keep a Colab session alive.

### Important Size & Storage Notes
- Full `unet_final.keras` (~370 MB) includes Adamax optimizer states. Before uploading to a Space (and to keep Git/LFS fast), export an inference-only copy in Colab (identical weights and predictions):
  ```python
  import tensorflow as tf
  m = tf.keras.models.load_model('unet_final.keras', compile=False)
  m.save('unet_final_infer.keras', include_optimizer=False)  # ~120 MB
  ```
  Rename/upload it as `models/unet_final.keras`.
- For `samples/`, export a lightweight 10-slice `samples/demo_samples.npz` (< 3 MB) instead of uploading the full 533-slice `test_preds.npz` if you want faster Space startup.
- Use **Git LFS** (or `huggingface_hub` `upload_folder` directly from Colab) for files > 10 MB (`unet_final.keras`, `a2c_features.zip`).
- Add the Hugging Face Spaces YAML header to the Space's `README.md`:
  ```yaml
  ---
  title: NeuroRefine AI
  sdk: streamlit
  sdk_version: 1.38.0
  python_version: "3.11"
  app_file: app.py
  ---
  ```
- **CPU Inference Note:** Single-slice U-Net + A2C inference runs comfortably on CPU (~0.3–1.2 s per slice after cached startup).

---

## Disclaimer

This application is an educational and research demonstration. It is not intended for clinical diagnosis or treatment.
