"""U-Net model loading, exact MRI preprocessing, and probability-map inference."""

from __future__ import annotations

import io
import tempfile
import zipfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from config import DEFAULT_UNET_PATH, IMG_SIZE, UNET_THRESHOLD


def _build_unet_architecture(input_size: tuple[int, int, int] = (256, 256, 3)):
    """Exact U-Net architecture from brain-tumor-segmentation-unet-dice-coef-89-6_(1).ipynb Cell 13."""
    from tensorflow.keras.layers import (
        Activation,
        BatchNormalization,
        Conv2D,
        Conv2DTranspose,
        Input,
        MaxPooling2D,
        concatenate,
    )
    from tensorflow.keras.models import Model

    inputs = Input(input_size)

    conv1 = Conv2D(64, (3, 3), padding="same")(inputs)
    bn1 = Activation("relu")(conv1)
    conv1 = Conv2D(64, (3, 3), padding="same")(bn1)
    bn1 = BatchNormalization(axis=3)(conv1)
    bn1 = Activation("relu")(bn1)
    pool1 = MaxPooling2D(pool_size=(2, 2))(bn1)

    conv2 = Conv2D(128, (3, 3), padding="same")(pool1)
    bn2 = Activation("relu")(conv2)
    conv2 = Conv2D(128, (3, 3), padding="same")(bn2)
    bn2 = BatchNormalization(axis=3)(conv2)
    bn2 = Activation("relu")(bn2)
    pool2 = MaxPooling2D(pool_size=(2, 2))(bn2)

    conv3 = Conv2D(256, (3, 3), padding="same")(pool2)
    bn3 = Activation("relu")(conv3)
    conv3 = Conv2D(256, (3, 3), padding="same")(bn3)
    bn3 = BatchNormalization(axis=3)(conv3)
    bn3 = Activation("relu")(bn3)
    pool3 = MaxPooling2D(pool_size=(2, 2))(bn3)

    conv4 = Conv2D(512, (3, 3), padding="same")(pool3)
    bn4 = Activation("relu")(conv4)
    conv4 = Conv2D(512, (3, 3), padding="same")(bn4)
    bn4 = BatchNormalization(axis=3)(conv4)
    bn4 = Activation("relu")(bn4)
    pool4 = MaxPooling2D(pool_size=(2, 2))(bn4)

    conv5 = Conv2D(1024, (3, 3), padding="same")(pool4)
    bn5 = Activation("relu")(conv5)
    conv5 = Conv2D(1024, (3, 3), padding="same")(bn5)
    bn5 = BatchNormalization(axis=3)(conv5)
    bn5 = Activation("relu")(bn5)

    up6 = concatenate([Conv2DTranspose(512, (2, 2), strides=(2, 2), padding="same")(bn5), conv4], axis=3)
    conv6 = Conv2D(512, (3, 3), padding="same")(up6)
    bn6 = Activation("relu")(conv6)
    conv6 = Conv2D(512, (3, 3), padding="same")(bn6)
    bn6 = BatchNormalization(axis=3)(conv6)
    bn6 = Activation("relu")(bn6)

    up7 = concatenate([Conv2DTranspose(256, (2, 2), strides=(2, 2), padding="same")(bn6), conv3], axis=3)
    conv7 = Conv2D(256, (3, 3), padding="same")(up7)
    bn7 = Activation("relu")(conv7)
    conv7 = Conv2D(256, (3, 3), padding="same")(bn7)
    bn7 = BatchNormalization(axis=3)(conv7)
    bn7 = Activation("relu")(bn7)

    up8 = concatenate([Conv2DTranspose(128, (2, 2), strides=(2, 2), padding="same")(bn7), conv2], axis=3)
    conv8 = Conv2D(128, (3, 3), padding="same")(up8)
    bn8 = Activation("relu")(conv8)
    conv8 = Conv2D(128, (3, 3), padding="same")(bn8)
    bn8 = BatchNormalization(axis=3)(conv8)
    bn8 = Activation("relu")(bn8)

    up9 = concatenate([Conv2DTranspose(64, (2, 2), strides=(2, 2), padding="same")(bn8), conv1], axis=3)
    conv9 = Conv2D(64, (3, 3), padding="same")(up9)
    bn9 = Activation("relu")(conv9)
    conv9 = Conv2D(64, (3, 3), padding="same")(bn9)
    bn9 = BatchNormalization(axis=3)(conv9)
    bn9 = Activation("relu")(bn9)

    conv10 = Conv2D(1, (1, 1), activation="sigmoid")(bn9)
    return Model(inputs=[inputs], outputs=[conv10])


def _get_custom_objects() -> dict[str, Any]:
    """Custom loss/metrics and compatibility aliases for the saved U-Net model."""
    import tensorflow as tf

    class Conv2DTransposeCompat(tf.keras.layers.Conv2DTranspose):
        """Ignore the default groups=1 field emitted by newer Keras serializers."""

        def __init__(self, *args, groups=1, **kwargs):
            if groups not in (None, 1):
                raise ValueError("This saved U-Net only supports groups=1 for Conv2DTranspose.")
            super().__init__(*args, **kwargs)

    def dice_coef(y_true, y_pred, smooth=1.0):
        y_true_f = tf.reshape(tf.cast(y_true, tf.float32), [-1])
        y_pred_f = tf.reshape(tf.cast(y_pred, tf.float32), [-1])
        inter = tf.reduce_sum(y_true_f * y_pred_f)
        return (2.0 * inter + smooth) / (tf.reduce_sum(y_true_f) + tf.reduce_sum(y_pred_f) + smooth)

    def dice_loss(y_true, y_pred, smooth=1.0):
        return 1.0 - dice_coef(y_true, y_pred, smooth)

    def iou_coef(y_true, y_pred, smooth=1.0):
        y_true_f = tf.cast(y_true, tf.float32)
        y_pred_f = tf.cast(y_pred, tf.float32)
        inter = tf.reduce_sum(y_true_f * y_pred_f)
        total = tf.reduce_sum(y_true_f + y_pred_f)
        return (inter + smooth) / (total - inter + smooth)

    return {
        "dice_coef": dice_coef,
        "dice_loss": dice_loss,
        "iou_coef": iou_coef,
        "Conv2DTranspose": Conv2DTransposeCompat,
    }


def load_unet_model(model_path: str | Path | None = None):
    """Load the trained Keras U-Net model safely without modifying the file on disk."""
    import tensorflow as tf

    path = Path(model_path) if model_path else DEFAULT_UNET_PATH
    if not path.exists():
        raise FileNotFoundError(f"U-Net model file not found: {path}")

    custom_objects = _get_custom_objects()
    try:
        return tf.keras.models.load_model(str(path), custom_objects=custom_objects, compile=False)
    except Exception as load_err:
        # Fallback for cross-Keras-version .keras archives: rebuild identical architecture & load weights
        if path.suffix == ".keras" and zipfile.is_zipfile(path):
            with zipfile.ZipFile(path, "r") as zf:
                weight_members = [m for m in zf.namelist() if m.endswith(".weights.h5") or m.endswith(".h5")]
                if weight_members:
                    model = _build_unet_architecture((IMG_SIZE[0], IMG_SIZE[1], 3))
                    with tempfile.NamedTemporaryFile(suffix=".weights.h5", delete=False) as tmp:
                        tmp.write(zf.read(weight_members[0]))
                        tmp_path = tmp.name
                    try:
                        model.load_weights(tmp_path)
                        return model
                    finally:
                        Path(tmp_path).unlink(missing_ok=True)
        raise RuntimeError(f"Failed to load U-Net model from {path}: {load_err}") from load_err


def _to_uint8_rgb(arr: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    """Validate and standardize an arbitrary slice array to uint8 RGB (H, W, 3)."""
    if not isinstance(arr, np.ndarray) or arr.ndim not in (2, 3):
        raise ValueError(f"Expected a 2D or 3D image array, got shape {getattr(arr, 'shape', None)}.")

    orig_shape = tuple(int(x) for x in arr.shape)
    orig_dtype = str(arr.dtype)

    if arr.ndim == 2:
        channels_orig = 1
        rgb = np.stack([arr, arr, arr], axis=-1)
    elif arr.shape[-1] == 1:
        channels_orig = 1
        rgb = np.repeat(arr, 3, axis=-1)
    elif arr.shape[-1] == 3:
        channels_orig = 3
        rgb = arr
    elif arr.shape[-1] == 4:
        channels_orig = 4
        rgb = arr[..., :3]
    else:
        raise ValueError(f"Unsupported channel count {arr.shape[-1]} in shape {arr.shape}. Expected 1, 3, or 4.")

    if np.issubdtype(rgb.dtype, np.floating):
        max_v = float(np.nanmax(rgb)) if rgb.size else 0.0
        if max_v <= 1.0 + 1e-6:
            rgb_u8 = np.clip(np.nan_to_num(rgb) * 255.0, 0, 255).astype(np.uint8)
        else:
            rgb_u8 = np.clip(np.nan_to_num(rgb), 0, 255).astype(np.uint8)
    elif rgb.dtype == np.uint8:
        rgb_u8 = rgb.copy()
    else:
        max_v = float(rgb.max()) if rgb.size else 0.0
        if max_v > 255.0:
            scale = 65535.0 if max_v > 4095.0 else max_v
            rgb_u8 = np.clip((rgb.astype(np.float32) / scale) * 255.0, 0, 255).astype(np.uint8)
        else:
            rgb_u8 = np.clip(rgb, 0, 255).astype(np.uint8)

    resized = (rgb_u8.shape[0], rgb_u8.shape[1]) != IMG_SIZE
    if resized:
        # Exact interpolation used in U-Net notebook Cell 7 load_xy()
        rgb_256 = cv2.resize(rgb_u8, IMG_SIZE, interpolation=cv2.INTER_NEAREST)
    else:
        rgb_256 = rgb_u8

    meta = {
        "original_shape": orig_shape,
        "original_dtype": orig_dtype,
        "channels_original": channels_orig,
        "processed_shape": tuple(int(x) for x in rgb_256.shape),
        "resized": resized,
        "interpolation": "INTER_NEAREST" if resized else "None (already 256x256)",
        "normalization": "float32 / 255.0",
    }
    return rgb_256, meta


def load_mri_from_bytes(file_bytes: bytes, filename: str) -> tuple[np.ndarray, dict[str, Any]]:
    """Load an uploaded MRI slice (.tif/.tiff/.png/.jpg/.npy/.npz) using notebook-exact RGB conventions."""
    ext = Path(filename).suffix.lower()
    if ext == ".npy":
        arr = np.load(io.BytesIO(file_bytes), allow_pickle=False)
        rgb_256, meta = _to_uint8_rgb(arr)
        meta["format"] = "NPY"
        return rgb_256, meta

    if ext == ".npz":
        with np.load(io.BytesIO(file_bytes), allow_pickle=False) as z:
            key = "img" if "img" in z.files else z.files[0]
            arr = z[key]
            if arr.ndim == 4:
                arr = arr[0]
        rgb_256, meta = _to_uint8_rgb(arr)
        meta["format"] = "NPZ"
        return rgb_256, meta

    buf = np.frombuffer(file_bytes, dtype=np.uint8)
    raw = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise ValueError(f"Could not decode '{filename}' as a valid MRI image.")

    if raw.ndim == 3:
        if raw.shape[2] == 3:
            raw = cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)
        elif raw.shape[2] == 4:
            raw = cv2.cvtColor(raw, cv2.COLOR_BGRA2RGB)

    rgb_256, meta = _to_uint8_rgb(raw)
    meta["format"] = ext.lstrip(".").upper() or "IMAGE"
    return rgb_256, meta


def load_mask_from_bytes(file_bytes: bytes, filename: str) -> np.ndarray:
    """Load an optional binary ground-truth mask matching U-Net notebook Cell 7 load_xy()."""
    ext = Path(filename).suffix.lower()
    if ext == ".npy":
        msk = np.load(io.BytesIO(file_bytes), allow_pickle=False)
    elif ext == ".npz":
        with np.load(io.BytesIO(file_bytes), allow_pickle=False) as z:
            key = "gt" if "gt" in z.files else ("mask" if "mask" in z.files else z.files[0])
            msk = z[key]
            if msk.ndim == 3:
                msk = msk[0]
    else:
        buf = np.frombuffer(file_bytes, dtype=np.uint8)
        msk = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
        if msk is None:
            raise ValueError(f"Could not decode '{filename}' as a valid mask image.")

    if msk.ndim == 3:
        msk = msk[..., 0]
    if msk.ndim != 2:
        raise ValueError(f"Expected a 2D mask array, got shape {msk.shape}.")

    if msk.shape != IMG_SIZE:
        msk = cv2.resize(msk.astype(np.float32), IMG_SIZE, interpolation=cv2.INTER_NEAREST)

    if float(msk.max()) > 1.0:
        return (msk > 127).astype(np.uint8)
    return (msk > 0.5).astype(np.uint8)


def predict_probability_map(model, img_rgb_256: np.ndarray) -> np.ndarray:
    """Run U-Net inference matching predict_probs() in U-Net notebook Cell 25."""
    if img_rgb_256.shape != (IMG_SIZE[0], IMG_SIZE[1], 3):
        raise ValueError(f"Expected (256, 256, 3) image, got {img_rgb_256.shape}.")
    x = img_rgb_256.astype("float32") / 255.0
    prob = model.predict(x[None, ...], batch_size=1, verbose=0)[0, ..., 0]
    return np.asarray(prob, dtype=np.float32)


def initial_mask_from_prob(prob_256: np.ndarray, threshold: float = UNET_THRESHOLD) -> np.ndarray:
    """Generate binary mask using probability > threshold (pipeline default: 0.5)."""
    return (np.asarray(prob_256, dtype=np.float32) > float(threshold)).astype(np.uint8)
