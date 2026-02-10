import numpy as np
import cv2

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

def edge_by_xor(image):
    """
    Expects a binary image

    Depends on the binarisation for filtering for now, can be changed later
    """
    shifted_img = image[1:, 1:]
    original = image[:-1, :-1]
    edges = np.logical_xor(shifted_img, original)
    return edges.astype(np.float32)

def compute_gradients(image):
    # Define Sobel Kernels
    Kx = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])
    Ky = np.array([[-1, -2, -1], [ 0,  0,  0], [ 1,  2,  1]])
    
    # Manual Convolution using NumPy slicing
    # We pad the image to keep the output the same size
    padded = np.pad(image, ((1, 1), (1, 1)), mode='edge')
    Gx = np.zeros_like(image, dtype=float)
    Gy = np.zeros_like(image, dtype=float)

    for i in range(3):
        for j in range(3):
            region = padded[i : i + image.shape[0], j : j + image.shape[1]]
            Gx += region * Kx[i, j]
            Gy += region * Ky[i, j]

    # 3. Gradient Magnitude
    magnitude = np.sqrt(Gx**2 + Gy**2)
    
    # 4. Gradient Orientation (in Radians)
    # This helps identify the 'tilt' of the edges later
    # Map angle to the half-circle range [0, pi)
    orientation = np.mod(np.arctan2(Gy, Gx), np.pi)
    
    return magnitude, orientation

def get_edge_map(magnitude, top_percentile=99):
    # Thresholding: Only keep the strongest edges
    threshold = np.percentile(magnitude, top_percentile)
    edge_map = magnitude*(magnitude > threshold)
    return edge_map

def get_normalized_edges(magnitude, orientation, percentile=95):
    # Step 3.1: Threshold by percentile (keep top 25-30%)
    edge_mask = (get_edge_map(magnitude, percentile)).astype(bool)
    
    # Extract coordinates and their corresponding data
    y_coords, x_coords = np.where(edge_mask, magnitude, 0).nonzero()
    grad_angles = orientation[edge_mask]
    
    # Step 3.2: Normalize orientation to [0, pi)
    # Edge direction is perpendicular to gradient direction
    # edge_angles = (grad_angles + np.pi/2) % np.pi
    
    return x_coords, y_coords, grad_angles

def find_line_clusters(magnitude, orientation, num_bins=32, rho_res=2):
    x, y, angles = get_normalized_edges(magnitude, orientation)

    # Step 3.3: Orientation binning
    bin_edges = np.linspace(0, np.pi, num_bins + 1)
    bin_indices = np.digitize(angles, bin_edges) - 1
    
    all_line_clusters = []
    
    for b in range(num_bins):
        # Filter pixels in this orientation bin
        mask = (bin_indices == b)
        if not np.any(mask): continue
        
        bx, by = x[mask], y[mask]
        theta_mean = np.mean(angles[mask])
        
        # Step 3.4: Compute rho for each pixel
        # rho = x*cos(theta) + y*sin(theta)
        rhos = bx * np.cos(theta_mean) + by * np.sin(theta_mean)
        
        # Simple 1D clustering on rho using a histogram or sorting
        # Here we use a histogram to find peaks (potential lines)
        counts, edges = np.histogram(rhos, bins=max(1, int((np.max(rhos)-np.min(rhos))/rho_res)))
        # print(counts)
        # Select histogram bins whose counts lie in the top 10 percentile
        if counts.size == 0:
            peaks = np.array([], dtype=int)
        else:
            thresh = np.percentile(counts, 90)
            peaks = np.where(counts >= thresh)[0]
        # print(f"Bin {b}: Found {len(peaks)} peaks in rho histogram with {len(bx)} points.")
        
        for p in peaks:
            rho_min, rho_max = edges[p], edges[p+1]
            cluster_mask = (rhos >= rho_min) & (rhos <= rho_max)
            all_line_clusters.append({
                'x': bx[cluster_mask], 'y': by[cluster_mask], 
                'theta': theta_mean, 'rho_bin': (rho_min + rho_max)/2
            })
            # print(f"Bin {b}: Found cluster with {np.sum(cluster_mask)} points, theta={theta_mean:.2f}, rho_bin={(rho_min + rho_max)/2:.2f}")
            
    return all_line_clusters

def extract_segments(clusters, min_support=50):
    segments = []
    
    for c in clusters:
        if len(c['x']) < min_support: continue
        
        # Step 3.5: Total Least Squares (using Centroid and SVD logic)
        mx, my = np.mean(c['x']), np.mean(c['y'])
        dx, dy = c['x'] - mx, c['y'] - my
        
        # Covariance matrix to find the direction of best fit
        cov = np.cov(dx, dy)
        if cov.ndim < 2: continue # Skip if singular
        
        eigenvalues, eigenvectors = np.linalg.eigh(cov)
        direction = eigenvectors[:, np.argmax(eigenvalues)] # Principal component
        
        # Step 3.6: Project points to find endpoints
        projections = dx * direction[0] + dy * direction[1]
        t_min, t_max = np.min(projections), np.max(projections)
        
        p1 = np.array([mx + t_min * direction[0], my + t_min * direction[1]])
        p2 = np.array([mx + t_max * direction[0], my + t_max * direction[1]])
        
        segments.append({'p1': p1, 'p2': p2, 'support': len(c['x'])})
        
    return segments

def intersect_lines(rho1, theta1, rho2, theta2, eps=1e-4):
    """Return intersection point (x,y) of two lines given in Hesse normal form:
    x*cos(theta) + y*sin(theta) = rho.

    Returns None if lines are (nearly) parallel or inputs are missing.
    """
    if rho1 is None or theta1 is None or rho2 is None or theta2 is None:
        return None
    c1, s1 = np.cos(theta1), np.sin(theta1)
    c2, s2 = np.cos(theta2), np.sin(theta2)
    det = c1 * s2 - s1 * c2
    if abs(det) < eps:
        return None
    x = (rho1 * s2 - rho2 * s1) / det
    y = (-rho1 * c2 + rho2 * c1) / det
    return np.array([x, y], dtype=float)

def build_intersection_graph(segments, img_shape, dist_tol=10):
    # 4.1 Prune segments (length/support threshold)
    # Using 5% of image diagonal as a minimum length heuristic
    diag = np.sqrt(img_shape[0]**2 + img_shape[1]**2)
    pruned = [s for s in segments if np.linalg.norm(s['p1'] - s['p2']) > (0.02 * diag)]
    
    n = len(pruned)
    intersections = {} # Key: (i, j), Value: point
    adj = [[] for _ in range(n)] # Adjacency list for the graph

    # 4.2 Compute all pairs
    for i in range(n):
        for j in range(i + 1, n):
            s1, s2 = pruned[i], pruned[j]
            
            # Intersection of infinite lines
            pt = intersect_lines(s1.get('rho'), s1.get('theta'), s2.get('rho'), s2.get('theta'))
            if pt is None:
                continue
            
            # Check if intersection is "near" the segments (within tolerance)
            # This ensures we are catching corners, not random crosses far away
            if is_near_segment(pt, s1, dist_tol) and is_near_segment(pt, s2, dist_tol):
                intersections[(i, j)] = pt
                adj[i].append(j)
                adj[j].append(i)
                
    return pruned, adj, intersections

def is_near_segment(pt, seg, tol):
    # Check if point is within 'tol' distance of the finite segment p1-p2
    p1, p2 = seg['p1'], seg['p2']
    # Vector projection logic
    v = p2 - p1
    w = pt - p1
    t = np.dot(w, v) / np.dot(v, v)
    if -tol/np.linalg.norm(v) <= t <= 1 + tol/np.linalg.norm(v):
        dist = np.linalg.norm(pt - (p1 + np.clip(t, 0, 1) * v))
        return dist < tol
    return False

def find_4_cycles(adj, intersections):
    quads = []
    n = len(adj)
    
    # 4.3 Search for cycles: a-b-c-d-a
    for a in range(n):
        for b in adj[a]:
            for c in adj[b]:
                if c == a: continue
                for d in adj[c]:
                    if d == b or d == a: continue
                    if a in adj[d]: # Cycle closed!
                        # 4.4 Extract corners
                        # Sort indices to avoid duplicate quads (a-b-c-d vs b-c-d-a)
                        nodes = tuple(sorted((a, b, c, d)))
                        # Get the 4 intersection points between consecutive segments
                        pts = [
                            get_inter(a, b, intersections),
                            get_inter(b, c, intersections),
                            get_inter(c, d, intersections),
                            get_inter(d, a, intersections)
                        ]
                        quads.append({'nodes': nodes, 'corners': np.array(pts)})
    
    # Remove duplicates from cyclic permutations
    unique_quads = {q['nodes']: q['corners'] for q in quads}.values()
    return list(unique_quads)

def get_inter(i, j, inter_dict):
    return inter_dict.get((min(i, j), max(i, j)))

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

    for _ in range(20000):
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

def process_frame(frame_color):
    # 1. Preprocessing
    binary = rgb_to_bin(frame_color)
    
    # 2. Morphological Edge (Dilation - Erosion)
    kernel = np.ones((3,3), np.uint8)
    dilated = cv2.dilate(binary, kernel)
    eroded = cv2.erode(binary, kernel)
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
                        
                    corners = find_curvature_peaks(path)
                    
                    # 4. If exactly 4 corners, highlight as a candidate
                    if len(corners) == 4:
                        pts = np.array(corners, np.int32).reshape((-1, 1, 2))
                        cv2.polylines(output_img, [pts], True, (0, 255, 0), 2)
                        for c in corners:
                            cv2.circle(output_img, (int(c[0]), int(c[1])), 5, (0, 0, 255), -1)
                            
    return output_img