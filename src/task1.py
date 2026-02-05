import numpy as np

def rgb_to_gray(frame):
    """
    Converts RGB to grayscale using the luminosity method.

    Parameter : numpy array of shape (H, W, 3) representing the RGB image.
    """
    weights = np.array([0.114, 0.587, 0.299], dtype=np.float32)
    gray = frame @ weights
    return gray.astype(np.float32) / 255.0
