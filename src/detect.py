import numpy as np
import cv2

def rgb_to_bin(frame):
    """
    Converts RGB to binary using a simple thresholding method.

    Parameter : numpy array of shape (H, W, 3) representing the RGB image.
    """
    weights = np.array([0.114, 0.587, 0.299], dtype=np.float32)
    gray = frame @ weights
    gray = gray.astype(np.float32) / 255.0
    result = (gray > 0.8).astype(np.float32)
    return result

def walk_perimeter(edge_map, start_pos, global_visited):
    h, w = edge_map.shape
    path = []
    curr = np.array(start_pos)
    
    # 8-neighbor directions (Clockwise)
    directions = [(0, -1), (1, -1), (1, 0), (1, 1), 
                  (0, 1), (-1, 1), (-1, 0), (-1, -1)]
    
    last_dir_idx = 0 

    for _ in range(10000):
        path.append(tuple(curr))
        x, y = curr
        
        # We need to find the NEXT pixel BEFORE we mark this one as visited.
        found_next = False
        next_pt = None
        new_dir_idx = 0

        for i in range(8):
            idx = (last_dir_idx + i) % 8
            dx, dy = directions[idx]
            nx, ny = x + dx, y + dy
            
            if 0 <= nx < w and 0 <= ny < h:
                # Check if it's an edge pixel and NOT visited
                if edge_map[ny, nx] > 0 and not global_visited[ny, nx]:
                    next_pt = np.array([nx, ny])
                    new_dir_idx = idx
                    found_next = True
                    break
        
        # NOW that we've found where we are going, mark the current neighborhood as 'dead'
        # This consumes the thickness behind and beside the current path
        y_min, y_max = max(0, y-1), min(h, y+2)
        x_min, x_max = max(0, x-1), min(w, x+2)
        global_visited[y_min:y_max, x_min:x_max] = True
        
        if found_next:
            curr = next_pt
            # Backtrack the search index slightly to keep hugging the outer perimeter
            last_dir_idx = (new_dir_idx + 5) % 8 
        else:
            # Check for loop closure (are we back near the start?)
            if len(path) > 50 and np.linalg.norm(np.array(path[0]) - curr) < 10:
                break
            break 
            
    return path

def find_curvature_peaks(path, window=12, peak_threshold=0.15):
    """
    Identifies corners by finding peaks in directional change.
    """
    pts = np.array(path)
    n = len(pts)
    if n < window * 2: return []

    # Calculate 'change' score (1 - cos_theta)
    scores = np.zeros(n)
    for i in range(n):
        p_mid = pts[i]
        p_prev = pts[(i - window) % n]
        p_next = pts[(i + window) % n]
        
        v1 = p_mid - p_prev
        v2 = p_next - p_mid
        
        m1, m2 = np.linalg.norm(v1), np.linalg.norm(v2)
        if m1 == 0 or m2 == 0: continue

        cos_theta = np.dot(v1, v2) / (m1 * m2)
        scores[i] = 1.0 - np.clip(cos_theta, -1.0, 1.0)

    # Find local maxima (peaks)
    corners = []
    for i in range(n):
        is_peak = True
        # Check window to ensure it's the highest change in this segment
        for j in range(i - window, i + window):
            if scores[j % n] > scores[i]:
                is_peak = False
                break
        
        if is_peak and scores[i] > peak_threshold:
            corners.append(path[i])

    return corners

def get_contours(binary):
    # 1. Preprocessing
    # binary = rgb_to_bin(frame_color)
    
    # 2. Morphological Edge (Dilation - Erosion)
    padded = np.pad(binary, 1, mode='edge')
    shifts = [
        padded[0:-2, 0:-2], padded[0:-2, 1:-1], padded[0:-2, 2:],
        padded[1:-1, 0:-2],                     padded[1:-1, 2:],
        padded[2:  , 0:-2], padded[2:  , 1:-1], padded[2:  , 2:]
    ]
    dilated = binary.copy()
    eroded = binary.copy()
    for shift in shifts:
        dilated = np.maximum(dilated, shift)
        eroded = np.minimum(eroded, shift)
    edge_map = dilated - eroded
    
    h, w = edge_map.shape
    global_visited = np.zeros_like(edge_map, dtype=bool)
    all_corners = []

    # 3. Scanning loop
    for y in range(0, h, 2):
        for x in range(0, w, 2):
            if edge_map[y, x] > 0 and not global_visited[y, x]:
                path = walk_perimeter(edge_map, (x, y), global_visited)
                
                if len(path) > 100: # Filter noise
                    corners = np.array(find_curvature_peaks(path))
                    # Sort corners in clockwise order
                    centroid = np.mean(corners, axis=0)
                    angles = np.arctan2(corners[:, 1] - centroid[1], corners[:, 0] - centroid[0])
                    corners = corners[np.argsort(angles)]

                    all_corners.append(corners)
                    
    return all_corners

def compute_homography(src_pts, dst_pts):
    """
    Computes the Homography matrix H such that dst = H * src.
    src_pts: 4 corners from the image [(u1, v1), ...]
    dst_pts: 4 corners of the target square [(0, 0), (200, 0), ...]
    """
    A = []
    for i in range(4):
        u, v = src_pts[i]
        x, y = dst_pts[i]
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