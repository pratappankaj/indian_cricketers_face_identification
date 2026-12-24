import numpy as np
from modules.face_detection import detect_faces

def test_blank_image_returns_list():
    assert isinstance(detect_faces(np.zeros((224,224,3),dtype=np.uint8)),list)
