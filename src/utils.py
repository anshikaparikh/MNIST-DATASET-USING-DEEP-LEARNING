import numpy as np
from PIL import Image, ImageOps


def preprocess_image(img: Image.Image, size=(28,28)) -> np.ndarray:
#Take a PIL image (mode 'RGB' or 'L') and convert to MNIST-like 28x28 array normalized to [0,1].
# ensure grayscale
    img = ImageOps.grayscale(img)
    # resize to target
    img = img.resize(size, Image.ANTIALIAS)
    # invert colors (Streamlit canvas gives dark on light; MNIST is white on black)
    img = ImageOps.invert(img)
    arr = np.asarray(img).astype('float32') / 255.0
    arr = arr.reshape(1, size[0], size[1], 1) # for CNN
    return arr


def preprocess_image_flat(img: Image.Image, size=(28,28)) -> np.ndarray:
#Return flattened image for ANN baseline
    arr = preprocess_image(img, size)
    return arr.reshape(1, -1)