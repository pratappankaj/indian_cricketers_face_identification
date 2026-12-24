import json
import numpy as np
import tensorflow as tf
from modules.face_detection import detect_faces
from modules.image_preprocessing import preprocess_face

def load_predictor(model_path, labels_path):
    model = tf.keras.models.load_model(model_path)
    with open(labels_path, encoding="utf-8") as f: labels = json.load(f)
    return model, labels

def predict_faces(image, model, labels, threshold=.65):
    results = []
    for box in detect_faces(image):
        probs = model.predict(np.expand_dims(preprocess_face(image, box), 0), verbose=0)[0]
        idx = int(np.argmax(probs)); confidence = float(probs[idx])
        results.append({"box": box, "name": labels[idx] if confidence >= threshold else "Unknown Person / Unable to Identify Reliably", "confidence": confidence, "top3": sorted(zip(labels, map(float, probs)), key=lambda p:p[1], reverse=True)[:3]})
    return results
