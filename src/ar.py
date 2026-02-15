import numpy as np
import cv2
import detect
import identify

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

# def pose_from_homography(H, K):
#     K_inv = np.linalg.inv(K)
#     B = K_inv @ H

#     b1 = B[:, 0]
#     b2 = B[:, 1]
#     b3 = B[:, 2]

#     scale = 1.0 / np.linalg.norm(b1)

#     r1 = scale * b1
#     r2 = scale * b2
#     r3 = np.cross(r1, r2)
#     t  = scale * b3

#     R = np.column_stack((r1, r2, r3))

#     # Orthonormalize
#     U, _, Vt = np.linalg.svd(R)
#     R = U @ Vt

#     return R, t


def build_projection_matrix(K, R, t):
    Rt = np.column_stack((R, t))
    projection = K @ Rt
    return projection


# def impose_3d_obj(color_frame, K):
#     binary = detect.rgb_to_bin(color_frame)
#     all_corners = detect.get_contours(binary)
#     for corners in all_corners:
#         if len(corners) == 4:
#             if not identify.desired_quad(binary, corners):
#                 continue
            
#             src_pts = np.array([[0, 0], [200-1, 0], [200-1, 200-1], [0, 200-1]], dtype=np.float32)
#             _, orientation = identify.readtag(binary, corners)
#             src_pts = np.roll(src_pts, -orientation+1) # Rotate corners to match orientation
#             # 2. Compute Inverse Homography:
#             H_inv = compute_homography(corners, src_pts)
#             R, t = pose_from_homography(H_inv, K)
#             projection = build_projection_matrix(K, R, t)
#             # print(projection.shape)
#             return projection @ np.array([[0, 0, 0, 1], [200, 0, 0, 1], [200, 200, 0, 1], [0, 200, 0, 1]]).T

def pose_from_homography(H, K):
    """
    Computes R and t from H. 
    H must map WORLD -> IMAGE.
    """
    K_inv = np.linalg.inv(K)
    # Normalized homography
    L = K_inv @ H
    
    # Extract columns
    l1 = L[:, 0]
    l2 = L[:, 1]
    l3 = L[:, 2] # This is actually the translation vector t

    # Calculate the scale factor (lambda) using the average of the first two columns
    # to be more robust against noise
    scale = (np.linalg.norm(l1) + np.linalg.norm(l2)) / 2
    
    r1 = l1 / scale
    r2 = l2 / scale
    t  = l3 / scale # Translation is now in 'tag-width' units
    
    # Calculate the third rotation vector (orthogonality)
    r3 = np.cross(r1, r2)
    
    # Orthonormalize R (Polar Decomposition via SVD)
    R = np.column_stack((r1, r2, r3))
    U, _, Vt = np.linalg.svd(R)
    R = U @ Vt
    
    return R, t

def impose_3d_obj(color_frame, K):
    binary = detect.rgb_to_bin(color_frame)
    all_corners = detect.get_contours(binary)
    for corners in all_corners:
        if len(corners) == 4:
            if not identify.desired_quad(binary, corners):
                continue
        
            # TARGET: Tag is 200 units wide in our virtual world
            # NOTE: Using float coordinates for precision
            world_pts = np.array([[0, 0], [199, 0], [199, 199], [0, 199]], dtype=np.float32)
            
            # FIX: Homography MUST be World -> Image
            # Old: compute_homography(corners, src_pts)
            # New: compute_homography(world_pts, corners)
            _, orientation = identify.readtag(binary, corners)
            world_pts = np.roll(world_pts, -orientation+1)

            H = compute_homography(world_pts, corners)
            
            R, t = pose_from_homography(H, K)
            projection = build_projection_matrix(K, R, t)
            
            # To test the corners:
            # These should land EXACTLY on your image corners
            test_points = np.array([
                [0, 0, 0, 1], 
                [199, 0, 0, 1], 
                [199, 199, 0, 1], 
                [0, 199, 0, 1]
            ]).T
            
            projected = projection @ test_points
            projected /= projected[2, :] # Divide by W
        
            return projected # Should match 'corners'