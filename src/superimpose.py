import numpy as np
import cv2
import detect
from identify import desired_quad, readtag

def compute_homography(corners, img_pts):
    """
    Computes the Homography matrix H such that dst = H * src.
    src_pts: 4 corners from the image [(u1, v1), ...]
    dst_pts: 4 corners of the target square [(0, 0), (200, 0), ...]
    """
    A = []
    for i in range(4):
        u, v = corners[i]
        x, y = img_pts[i]
        # Two equations per point pair
        A.append([-u, -v, -1,  0,  0,  0,  u*x,  v*x,  x])
        A.append([ 0,  0,  0, -u, -v, -1,  u*y,  v*y,  y])
    
    A = np.array(A)
    
    # Solve Ah = 0 using SVD
    # U, S, Vh = np.linalg.svd(A)
    # The solution is the last row of Vh (or last column of V)
    _, _, Vh = np.linalg.svd(A)
    L = Vh[-1, :]
    
    # Reshape into 3x3 matrix and normalize
    H = L.reshape(3, 3)
    return H / H[2, 2]

def overlay_warped_picture(binary, overlay_image, picture_address, corners):
    """
    Overwrites the tag in the frame with a 200x200 picture.
    Respects source boundaries to prevent 'looking for non-existent pixels'.
    """
    # 1. Define the 'Ideal' Target Space (your 200x200 source)
    # Order: TL, TR, BR, BL (ensure this matches your 'corners' order)
    picture = cv2.imread(picture_address)
    h, w = picture.shape[:2]
    src_pts = np.array([[0, 0], [w-1, 0], [w-1, h-1], [0, h-1]], dtype=np.float32)
    _, orientation = readtag(binary, corners)
    corners = np.roll(corners, orientation+1, axis=0) # Rotate corners to match orientation
    # 2. Compute Inverse Homography: (Scene -> 200x200)
    H_inv = compute_homography(corners, src_pts)
    
    # 3. Define Bounding Box of the tag in the scene
    pts = np.array(corners)
    x_min, y_min = np.floor(pts.min(axis=0)).astype(int)
    x_max, y_max = np.ceil(pts.max(axis=0)).astype(int)
    
    # 4. Generate local Scene ROI coordinate
    roi_h, roi_w = y_max - y_min, x_max - x_min
    yy, xx = np.indices((roi_h, roi_w))
    xx += x_min
    yy += y_min
    
    # 5. Project Scene pixels BACK to the 200x200 image space
    # Vectors of [x, y, 1]
    scene_points = np.stack([xx.ravel(), yy.ravel(), np.ones(xx.size)])
    transformed = H_inv @ scene_points
    
    # Normalize (Division by W)
    u_raw = transformed[0, :]
    v_raw = transformed[1, :]
    
    # Reshape back to ROI shape
    u = u_raw.reshape(roi_h, roi_w)
    v = v_raw.reshape(roi_h, roi_w)
    
    # 6. THE BOUNDARY FILTER
    # Only keep pixels that land within the 200x200 source picture
    mask = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    
    # 7. Apply Overwrite
    # We only pull pixels for coordinates inside the mask
    u_idx = u[mask].astype(int)
    v_idx = v[mask].astype(int)

    # Grab the ROI from the output frame
    roi_view = overlay_image[y_min:y_max, x_min:x_max]
    
    # Replace only the valid 'inside-the-tag' pixels
    roi_view[mask] = picture[v_idx, u_idx]
    
    return overlay_image

def superimpose(frame_color, picture_address):
    """
    Main function to superimpose a picture onto the detected tag in the frame.
    """
    binary = detect.rgb_to_bin(frame_color)
    overlay_image = np.zeros_like(frame_color)
    
    all_corners = detect.get_contours(binary)
    
    for corners in all_corners:
        if len(corners) == 4:
            if not desired_quad(binary, corners):
                continue
            
            overlay_image = cv2.add(overlay_image, overlay_warped_picture(binary, overlay_image, picture_address, corners))
    
    return overlay_image