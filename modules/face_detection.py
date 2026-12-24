import cv2
import numpy as np

_CASCADE = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

def detect_faces(image: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Return face boxes as (x, y, width, height) for an RGB or BGR image."""
    if image is None or image.size == 0:
        return []
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY if image.ndim == 3 else cv2.COLOR_GRAY2BGR)
    if gray.ndim == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    return [tuple(map(int, box)) for box in _CASCADE.detectMultiScale(gray, 1.1, 5, minSize=(30, 30))]

def crop_face(image: np.ndarray, box: tuple[int, int, int, int], size=(224, 224)) -> np.ndarray:
    x, y, w, h = box
    face = image[max(y, 0):y+h, max(x, 0):x+w]
    if face.size == 0:
        raise ValueError("Face crop is empty")
    return cv2.resize(face, size)
