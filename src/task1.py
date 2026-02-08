import numpy as np

def rgb_to_gray(frame):
    """
    Converts RGB to grayscale using the luminosity method.

    Parameter : numpy array of shape (H, W, 3) representing the RGB image.
    """
    weights = np.array([0.114, 0.587, 0.299], dtype=np.float32)
    gray = frame @ weights
    return gray.astype(np.float32) / 255.0

def rgb_to_bin(frame):
    """
    Converts RGB to binary using a simple thresholding method.

    Parameter : numpy array of shape (H, W, 3) representing the RGB image.
    """
    gray = rgb_to_gray(frame)
    result = (gray > 0.8).astype(np.float32)
    return result

def convolve(image, kernel):
    kH, kW = kernel.shape
    pH = kH//2
    pW = kW//2
    padded_img = np.pad(image, ((pH, pH), (pW, pW)), mode='constant', constant_values=0)
    result = np.zeros_like(image, dtype=np.float32)
    for i in range(image.shape[0]):
        for j in range(image.shape[1]):
            reg = padded_img[i:i+kH, j:j+kW]
            result[i,j] = np.sum(reg*kernel)
    return result

def gaussian(size=5, var=1.0):
    k = size//2
    x,y = np.mgrid[-k:k+1, -k:k+1]
    g = np.exp(-(x**2 + y**2)/(2*var**2))
    return g/g.sum()

sobel_x = np.array([[-1,0,1],[-2,0,2],[-1,0,1]], dtype=np.float32)
sobel_y = np.array([[-1,-2,-1],[0,0,0],[1,2,1]], dtype=np.float32)

def harris_corner(image, window=5, var=1.0, k=0.04, threshold=0.01):
    gray = rgb_to_bin(image)

    Ix = convolve(gray, sobel_x)
    Iy = convolve(gray, sobel_y)
    Ixx = Ix**2
    Iyy = Iy**2
    Ixy = Ix*Iy

    g = gaussian(window, var)
    Sxx = convolve(Ixx, g)
    Syy = convolve(Iyy, g)
    Sxy = convolve(Ixy, g)

    R = (Sxx * Syy - Sxy**2) - k*(Sxx + Syy)**2
    R_mx = np.max(R)
    corners = np.zeros_like(R, dtype=np.float32)
    corners[R>threshold*R_mx] = 1.0

    print(1)

    return corners, R

def edge_by_xor(image):
    """
    Expects a binary image
    """
    shifted_img = image[1:, 1:]
    original = image[:-1, :-1]
    edges = np.logical_xor(shifted_img, original)
    return edges.astype(np.float32)