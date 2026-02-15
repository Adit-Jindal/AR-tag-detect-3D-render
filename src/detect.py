import numpy as np
import cv2

def rgb_to_bin(frame):
    """
    Converts RGB to binary using adaptive thresholding (Integral Image).

    Parameter : numpy array of shape (H, W, 3) representing the RGB image.
    """
    weights = np.array([0.114, 0.587, 0.299], dtype=np.float32)
    gray = frame @ weights
    # gray = gray.astype(np.float32) / 255.0
    # result = (gray > 0.8).astype(np.float32)
    gray = gray / 255.0
    
    h, w = gray.shape
    
    # Integral image for fast local sum
    integral = np.pad(gray, ((1, 0), (1, 0)), mode='constant')
    integral = integral.cumsum(axis=0).cumsum(axis=1)
    
    block_size = 401
    C = 0.05
    r = block_size // 2
    
    y, x = np.mgrid[0:h, 0:w]
    y1 = np.maximum(y - r, 0)
    x1 = np.maximum(x - r, 0)
    y2 = np.minimum(y + r + 1, h)
    x2 = np.minimum(x + r + 1, w)
    
    local_sum = integral[y2, x2] - integral[y1, x2] - integral[y2, x1] + integral[y1, x1]
    count = (y2 - y1) * (x2 - x1)
    
    result = (gray > (local_sum / count - C)).astype(np.float32)
    return result


def walk_perimeter(edge_map, start_pos, global_visited):
    h, w = edge_map.shape
    path = []
    curr = np.array(start_pos)
    
    # 8-neighbor directions (Clockwise)
    directions = [(0, -1), (1, -1), (1, 0), (1, 1), 
                  (0, 1), (-1, 1), (-1, 0), (-1, -1)]
    # Pre-defined to avoid re-creation in loop
    directions = np.array([(0, -1), (1, -1), (1, 0), (1, 1), 
                           (0, 1), (-1, 1), (-1, 0), (-1, -1)])
    
    last_dir_idx = 0 

    for _ in range(5000): # Limit iterations to prevent infinite loops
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
        # Only mark the exact pixel to avoid breaking sharp turns, 
        # unless we want to consume thickness. 
        # For safety, we mark the current pixel.
        global_visited[y, x] = True
        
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

def convex_hull(points):
    """
    Computes the convex hull of a set of 2D points using the Monotone Chain algorithm.
    """
    # Remove duplicates and sort by x, then y
    unique_points = list(set(points))
    if len(unique_points) < 3:
        return np.array(unique_points)
        
    pts = sorted(unique_points, key=lambda p: (p[0], p[1]))

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    # Build lower hull
    lower = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)

    # Build upper hull
    upper = []
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)

    return np.array(lower[:-1] + upper[:-1])

def simplify_contour(path, epsilon=4.0):
    """
    Simplifies a contour using the Ramer-Douglas-Peucker algorithm.
    """
    pts = np.array(path)
    
    # 1. Find the point with the maximum distance from the first point to split the loop
    dists = np.linalg.norm(pts - pts[0], axis=1)
    farthest_idx = np.argmax(dists)

    # Split into two segments: 0->farthest and farthest->0 (wrapped)
    seg1 = pts[:farthest_idx+1]
    seg2 = np.vstack((pts[farthest_idx:], pts[0]))

    def rdp(points, eps):
        if len(points) < 3:
            return np.array([points[0], points[-1]])
        
        # Find point with max perpendicular distance from line segment [start, end]
        start, end = points[0], points[-1]
        vec = end - start
        diff = points - start
        
        if np.linalg.norm(vec) == 0:
            d = np.linalg.norm(diff, axis=1)
        else:
            # 2D cross product: (x1*y2 - x2*y1) / length
            num = np.abs(vec[0] * diff[:, 1] - vec[1] * diff[:, 0])
            d = num / np.linalg.norm(vec)
        
        index = np.argmax(d)
        dmax = d[index]

        if dmax > eps:
            # Recurse
            left = rdp(points[:index+1], eps)
            right = rdp(points[index:], eps)
            return np.vstack((left[:-1], right))
        else:
            return np.array([start, end])
    simp1 = rdp(seg1, epsilon)
    simp2 = rdp(seg2, epsilon)
    
    # Combine, removing duplicate join points
    simplified = np.vstack((simp1[:-1], simp2[:-1]))
    
    return simplified

def get_contours(binary):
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
                
                if len(path) > 50: # Filter noise
                    hull = convex_hull(path)
                    corners = simplify_contour(hull, epsilon=5.0)
                    # Sort corners in clockwise order
                    centroid = np.mean(corners, axis=0)
                    angles = np.arctan2(corners[:, 1] - centroid[1], corners[:, 0] - centroid[0])
                    corners = corners[np.argsort(angles)]

                    all_corners.append(corners)
                    
    return all_corners


# def rgb_to_bin(image, block_size=440, C=4):
    
#     #Adaptive mean threshold → binary (0 or 255).
#     #Everything becomes white (255) EXCEPT pixels significantly darker than the local mean.

#     weights = np.array([0.114, 0.587, 0.299], dtype=np.float32)
#     # print(image.shape)
#     image = image @ weights

#     def gaussian_kernel_1d(size=5, sigma=1.0):
#         assert size % 2 == 1
#         ax = np.arange(-(size//2), size//2 + 1)
#         kernel = np.exp(-(ax**2) / (2 * sigma**2))
#         kernel /= np.sum(kernel)
#         return kernel

#     def gaussian_blur_numpy(gray, size=5, sigma=1.0):
#         kernel = gaussian_kernel_1d(size, sigma)
#         pad = size // 2

#         # Horizontal pass
#         padded = np.pad(gray, ((0,0),(pad,pad)), mode='reflect')
#         temp = np.zeros_like(gray, dtype=np.float64)

#         for i in range(gray.shape[0]):
#             for j in range(gray.shape[1]):
#                 temp[i,j] = np.sum(
#                     padded[i, j:j+size] * kernel
#                 )

#         # Vertical pass
#         padded = np.pad(temp, ((pad,pad),(0,0)), mode='reflect')
#         output = np.zeros_like(gray, dtype=np.float64)

#         for i in range(gray.shape[0]):
#             for j in range(gray.shape[1]):
#                 output[i,j] = np.sum(
#                     padded[i:i+size, j] * kernel
#                 )

#         return output.astype(gray.dtype)
    
#     image = gaussian_blur_numpy(image)
    
#     img = image.astype(np.float64)
#     h, w = img.shape
#     pad = block_size // 2

#     # Build integral image (one extra row/col of zeros at top-left)
#     integral = np.pad(img, ((1, 0), (1, 0)), mode='constant', constant_values=0)
#     integral = integral.cumsum(axis=0).cumsum(axis=1)

#     # Block corner coordinates (clamped to image bounds)
#     y, x = np.mgrid[0:h, 0:w]
#     y1 = np.clip(y - pad, 0, h - 1)
#     y2 = np.clip(y + pad, 0, h - 1) + 1
#     x1 = np.clip(x - pad, 0, w - 1)
#     x2 = np.clip(x + pad, 0, w - 1) + 1

#     # Fast block sum from integral image
#     block_sum = (integral[y2, x2] - integral[y1, x2]
#                  - integral[y2, x1] + integral[y1, x1])
#     block_count = (y2 - y1) * (x2 - x1)
#     local_mean = np.clip(block_sum / block_count, 0, 254)

#     # Dark pixels -> black (0), everything else -> white (255)
#     threshold = local_mean - C
#     binary = np.where(img < threshold, 0, 255).astype(np.uint8)
#     return binary

# def rgb_to_bin(image, percentile=95):
#     """
#     Keep top (100 - percentile)% brightest pixels as white.
#     Everything else becomes black.

#     gray: 2D grayscale image (uint8)
#     percentile: e.g. 95 means top 5% become white
#     """
#     weights = np.array([0.114, 0.587, 0.299], dtype=np.float32)
#     gray = image @ weights

#     # Flatten to compute percentile
#     thresh = np.percentile(gray, percentile)-20

#     # Apply threshold
#     binary = np.where(gray >= thresh, 255, 0).astype(np.uint8)

#     return binary
