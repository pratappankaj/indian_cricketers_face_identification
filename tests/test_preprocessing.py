import numpy as np
import pytest
from modules.image_preprocessing import preprocess_face, load_rgb

def test_resize_normalize_with_box():
    image=np.zeros((50,60,3),dtype=np.uint8)
    result=preprocess_face(image,(0,0,30,30))
    assert result.shape==(224,224,3) and result.min()>=0 and result.max()<=1

def test_invalid_image_rejected():
    with pytest.raises(ValueError): preprocess_face(None)
