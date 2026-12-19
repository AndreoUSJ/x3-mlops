"""FastAPI image explanation endpoint for MLflow-registered models."""
import base64
import io
import logging
from functools import lru_cache
from threading import Lock
from uuid import uuid4

import mlflow.pytorch
import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError
from mlflow import MlflowClient

from .config import CLASS_NAMES, MODEL_NAME, MODEL_VARIANTS
from .explain import explain_image, overlay_png

app = FastAPI(title="X3 shortcut learning", version="1.0.0")
logger = logging.getLogger("uvicorn.error")
EXPLANATION_LOCK = Lock()
torch.set_num_threads(min(4, torch.get_num_threads()))


@lru_cache(maxsize=2)
def get_model(version: str):
    model = mlflow.pytorch.load_model(f"models:/{MODEL_NAME}/{version}", map_location="cpu")
    return model.eval()


@app.get("/health")
def health():
    return {"status": "ok", "mlflow_model": MODEL_NAME}


@app.get("/models")
def models():
    try:
        client = MlflowClient()
        return {alias: {"version": client.get_model_version_by_alias(MODEL_NAME, alias).version}
                for alias in MODEL_VARIANTS}
    except Exception as e:
        logger.exception("Could not read X3 registry aliases")
        raise HTTPException(503, f"Register both models in MLflow first: {e}") from e


@app.post("/explain")
def explain(file: UploadFile = File(...),
            model_variant: str = Form("watermarked"),
            method: str = Form("gradcam"),
            lime_samples: int = Form(150)):
    if model_variant not in MODEL_VARIANTS:
        raise HTTPException(400, "model_variant must be clean or watermarked")
    if method not in {"gradcam", "lime"}:
        raise HTTPException(400, "method must be gradcam or lime")
    if not 20 <= lime_samples <= 1000:
        raise HTTPException(400, "lime_samples must be between 20 and 1000")
    raw = file.file.read(8 * 1024 * 1024 + 1)
    if len(raw) > 8 * 1024 * 1024:
        raise HTTPException(413, "Image must be at most 8 MB")
    try:
        with Image.open(io.BytesIO(raw)) as source:
            if source.width * source.height > 16_000_000:
                raise HTTPException(413, "Image must be at most 16 megapixels")
            image = source.convert("RGB")
    except Image.DecompressionBombError as e:
        raise HTTPException(413, "Image must be at most 16 megapixels") from e
    except (UnidentifiedImageError, OSError, ValueError) as e:
        raise HTTPException(400, "Not a valid image") from e
    try:
        client = MlflowClient()
        version = client.get_model_version_by_alias(MODEL_NAME, model_variant)
        # Grad-CAM attaches temporary hooks to the shared model. Serialize the
        # forward passes so concurrent requests cannot fire each other's hooks.
        with EXPLANATION_LOCK:
            model = get_model(version.version)
            result = explain_image(model, image, method=method, lime_samples=lime_samples)
            predicted_wnid = sorted(CLASS_NAMES)[result.predicted_index]
            png = overlay_png(image, result, title=f"{method.upper()} | {CLASS_NAMES[predicted_wnid]}")
    except Exception as e:
        logger.exception("Could not generate %s for @%s", method, model_variant)
        raise HTTPException(503, "Model or explanation unavailable. Check the API and MLflow logs.") from e
    response = {
        "model_variant": model_variant, "model_version": version.version, "method": method,
        "predicted_class": CLASS_NAMES[predicted_wnid], "predicted_wordnet_id": predicted_wnid,
        "confidence": result.confidence,
        "watermark_attribution_share": result.watermark_attribution_share,
        "explanation_time_ms": result.elapsed_ms,
    }
    artifact = f"live_explanations/{uuid4().hex}"
    try:
        with Image.open(io.BytesIO(png)) as overlay:
            client.log_image(version.run_id, overlay, artifact_file=f"{artifact}/overlay.png")
        client.log_dict(version.run_id, response, f"{artifact}/result.json")
    except Exception as e:
        logger.exception("Could not log explanation for %s version %s", MODEL_NAME, version.version)
        raise HTTPException(503, "Could not log the explanation to MLflow.") from e
    return {
        **response, "mlflow_run_id": version.run_id, "mlflow_artifact": artifact,
        "overlay_png_base64": base64.b64encode(png).decode("ascii"),
    }
