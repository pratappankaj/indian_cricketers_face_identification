from functools import lru_cache
from io import BytesIO
import base64
import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, UnidentifiedImageError
from config import MODEL_PATH, CLASS_NAMES_PATH, CONFIDENCE_THRESHOLD
from modules.prediction import load_predictor, predict_faces

app = FastAPI(title="Cricket Face Identification API", version="1.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

@lru_cache(maxsize=1)
def predictor():
    if not MODEL_PATH.exists() or not CLASS_NAMES_PATH.exists():
        raise FileNotFoundError("Model not trained. Run python training/train_model.py first.")
    return load_predictor(MODEL_PATH, CLASS_NAMES_PATH)

@app.get("/api/health")
def health():
    return {"ready": MODEL_PATH.exists() and CLASS_NAMES_PATH.exists(), "model": MODEL_PATH.name}

@app.post("/api/identify")
async def identify(file: UploadFile = File(...)):
    try:
        raw = await file.read()
        image = np.asarray(Image.open(BytesIO(raw)).convert("RGB"))
    except (OSError, UnidentifiedImageError, ValueError):
        raise HTTPException(400, "Please provide a valid JPG, JPEG, or PNG image.")
    try:
        model, labels = predictor()
        found = predict_faces(image, model, labels, CONFIDENCE_THRESHOLD)
    except FileNotFoundError as exc:
        raise HTTPException(503, str(exc))
    if not found:
        return {"faces": [], "message": "No face detected. Please upload a clear photograph."}
    annotated = image.copy()
    for item in found:
        x,y,w,h=item["box"]; cv2.rectangle(annotated,(x,y),(x+w,y+h),(35,165,95),3)
        item["box"] = list(item["box"])
    encoded = base64.b64encode(Image.fromarray(annotated).convert("JPEG") if False else cv2.imencode(".jpg", cv2.cvtColor(annotated,cv2.COLOR_RGB2BGR))[1]).decode("ascii")
    return {"faces": found, "annotated_image": "data:image/jpeg;base64," + encoded}
