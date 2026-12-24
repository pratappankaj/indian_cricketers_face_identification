import numpy as np
from modules.prediction import predict_faces

def test_no_face_returns_empty():
    class Model: pass
    assert predict_faces(np.zeros((224,224,3),dtype=np.uint8),Model(),["A"])==[]
