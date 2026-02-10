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

def get_binary_edge_map(binary):
    
    # 2. Morphological Gradient (Manual 3x3 Dilation/Erosion)
    # We use a 3x3 structuring element (box)
    pad = 1
    padded = np.pad(binary, ((pad, pad), (pad, pad)), mode='edge')
    
    dilated = np.zeros_like(binary)
    eroded = np.zeros_like(binary)
    
    # Manual sliding window for max (dilation) and min (erosion)
    for i in range(binary.shape[0]):
        for j in range(binary.shape[1]):
            window = padded[i:i+3, j:j+3]
            dilated[i, j] = np.max(window)
            eroded[i, j] = np.min(window)
            
    # Gradient = Dilation - Erosion
    # This leaves only pixels where white meets black (the edges)
    edge_map = dilated - eroded
    
    return edge_map

def extract_line_segments(edge_map, min_pixels=30):
    from scipy.ndimage import label # For connected components //////// not allowed, just using for now
    
    # Group connected pixels
    labeled_array, num_features = label(edge_map > 0)
    segments = []
    
    for i in range(1, num_features + 1):
        # Get coordinates of all pixels in this component
        y, x = np.where(labeled_array == i)
        
        if len(x) < min_pixels:
            continue
            
        # Fit line using PCA (Total Least Squares)
        coords = np.vstack([x, y]).T
        centroid = np.mean(coords, axis=0)
        
        # Center the data
        centered = coords - centroid
        # Singular Value Decomposition to find the principal direction
        _, _, vh = np.linalg.svd(centered)
        direction = vh[0] # The vector of the line
        
        # Project points onto the line to find endpoints
        projections = centered @ direction
        t_min, t_max = np.min(projections), np.max(projections)
        
        p1 = centroid + t_min * direction
        p2 = centroid + t_max * direction
        
        segments.append({
            'p1': p1, 
            'p2': p2, 
            'theta': np.arctan2(direction[1], direction[0]),
            'support': len(x)
        })
        
    return segments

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

def has_decent_angles(corners, lo_threshold_deg=30, hi_threshold_deg=150):
    lo_threshold, hi_threshold = np.deg2rad(lo_threshold_deg), np.deg2rad(hi_threshold_deg)
    cross_sign = None

    for i in range(4):
        prev = corners[(i - 1) % 4]
        curr = corners[i]
        next = corners[(i + 1) % 4]

        v1 = (np.float64)(prev - curr)
        v2 = (np.float64)(next - curr)

        cross_z = v1[0] * v2[1] - v1[1] * v2[0]

        if np.isclose(cross_z, 0):
            return False  # collinear → not strictly convex

        sign = np.sign(cross_z)

        if cross_sign is None:
            cross_sign = sign
        elif sign != cross_sign:
            return False  # concave or self-intersecting

        # normalize
        v1 /= np.linalg.norm(v1)
        v2 /= np.linalg.norm(v2)

        # angle between vectors
        angle = np.arccos(np.clip(np.dot(v1, v2), -1.0, 1.0))

        if angle < lo_threshold or angle > hi_threshold:
            return False  # sharp orb blunt corner found

    return True

def process_frame(frame_color):
    # 1. Preprocessing
    binary = rgb_to_bin(frame_color)
    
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
    output_img = frame_color.copy()

    # 3. Scanning loop
    for y in range(0, h, 2):
        for x in range(0, w, 2):
            if edge_map[y, x] > 0 and not global_visited[y, x]:
                path = walk_perimeter(edge_map, (x, y), global_visited)
                
                if len(path) > 100: # Filter noise
                    # Draw the walk path in blue
                    for pt in path:
                        output_img[pt[1]][pt[0]] = [255, 0, 0]
                        
                    corners = np.array(find_curvature_peaks(path))
                    # Sort corners in clockwise order
                    centroid = np.mean(corners, axis=0)
                    angles = np.arctan2(corners[:, 1] - centroid[1], corners[:, 0] - centroid[0])
                    corners = corners[np.argsort(angles)]
                    
                    # 4. If exactly 4 corners, highlight as a candidate
                    if len(corners) == 4:
                        print(f"Found quad with corners: {corners}")
                        if not has_decent_angles(corners):
                            continue
                        if not verify_tag_polarity(binary, np.array(corners)):
                            continue

                        pts = np.array(corners, np.int32).reshape((-1, 1, 2))
                        centroid = np.mean(corners, axis=0)
                        tag, rot = readtag(binary, corners)
                        cv2.putText(output_img, f"ID:{tag}", (int(centroid[0])-10, int(centroid[1])), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 5)
                        cv2.polylines(output_img, [pts], True, (0, 255, 0), 2)
                        for c in corners:
                            cv2.circle(output_img, (int(c[0]), int(c[1])), 5, (0, 0, 255), -1)
                            
    return output_img

def verify_tag_polarity(binary, corners, edge_depth=5):
    """
    Checks if the edges of the quad are actually the thick black border.
    """
    # 1. Sort corners clockwise
    centroid = np.mean(corners, axis=0)
    
    h, w = binary.shape
    black_pixel_count = 0
    
    # 2. Check the midpoint of each of the 4 edges
    for i in range(4):
        p1 = corners[i]
        p2 = corners[(i + 1) % 4]
        mid = (p1 + p2) / 2
        
        # We sample a small 3x3 patch at the midpoint
        # Since our 'walk' was on the outermost edge, 'mid' is on the black/white boundary
        # Let's look 2-3 pixels 'inward' towards the centroid
        vec_to_center = centroid - mid
        vec_to_center /= np.linalg.norm(vec_to_center)

        edge_depth = np.linalg.norm(p1 - p2) / 8
        
        sample_pt = mid + vec_to_center * edge_depth
        sx, sy = int(sample_pt[0]), int(sample_pt[1])
        if 0 <= sx < w and 0 <= sy < h:
            if binary[sy, sx] == 0: # If it's black
                black_pixel_count += 1

    # If most of our inward samples are black, it's the tag border!
    # (4 edges * edge_depth samples = 20 possible black hits)
    return black_pixel_count > 3

def readtag(binary, corners):
    centroid = np.mean(corners, axis=0)
    orientation = 0
    for ori in range(4):
        pos = corners[ori]*0.4 + centroid*0.6
        if binary[int(pos[1]), int(pos[0])] > 0: # white
            orientation = ori
            break
    ans = 0
    for i in range(4):
        pos = corners[(orientation+i)%4]*0.1 + centroid*0.9
        bit = binary[int(pos[1]), int(pos[0])] > 0
        ans = (ans << 1) | (1-bit)
    return ans, orientation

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