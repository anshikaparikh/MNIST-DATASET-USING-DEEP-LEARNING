import numpy as np
from tensorflow.keras.models import load_model
from PIL import Image
from .utils import preprocess_image, preprocess_image_flat




def load_cnn(path='models/cnn_model.h5'):
    return load_model(path)




def load_ann(path='models/ann_model.h5'):
    return load_model(path)




def predict_cnn(model, pil_image):
    arr = preprocess_image(pil_image)
    preds = model.predict(arr)
    return int(np.argmax(preds)), float(np.max(preds))




def predict_ann(model, pil_image):
    arr = preprocess_image_flat(pil_image)
    preds = model.predict(arr)
    return int(np.argmax(preds)), float(np.max(preds))