import numpy as np
from PIL import Image, UnidentifiedImageError
from modules.face_detection import detect_faces, crop_face

def load_rgb(path):
    try:
        with Image.open(path) as im:
            return np.asarray(im.convert("RGB"))
    except (OSError, UnidentifiedImageError):
        return None

def preprocess_face(image, box=None, size=(224, 224)):
    if image is None:
        raise ValueError("Invalid image")
    if box is None:
        faces = detect_faces(image)
        if len(faces) != 1:
            raise ValueError(f"Expected one face, detected {len(faces)}")
        box = faces[0]
    return crop_face(image, box, size).astype(np.float32) / 255.0
