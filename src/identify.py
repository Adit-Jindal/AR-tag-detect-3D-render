import numpy as np
import cv2
import detect

def has_decent_angles(corners, lo_threshold_deg=30, hi_threshold_deg=150):
    """
    rejects quadrilaterals with absurd angles (too sharp or too blunt) or that are not strictly convex
    """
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

def verify_tag_polarity(binary, corners, edge_depth=5):
    """
    Checks if the edges of the quad are actually the thick black border.
    """
    # 1. Sort corners clockwise
    centroid = np.mean(corners, axis=0)
    
    h, w = binary.shape
    black_count = 0
    white_count = 0
    
    # 2. Check the midpoint of each of the 4 edges
    # 2. Check the midpoint of each of the 4 edges AND the corners
    for i in range(4):
        p1 = corners[i]
        p2 = corners[(i + 1) % 4]
        mid = (p1 + p2) / 2
        
        # We sample a small 3x3 patch at the midpoint
        # Since our 'walk' was on the outermost edge, 'mid' is on the black/white boundary
        # Let's look 2-3 pixels 'inward' towards the centroid
        vec_to_center = centroid - mid
        dist = np.linalg.norm(vec_to_center)
        if dist > 0: vec_to_center /= dist

        edge_depth = np.linalg.norm(p1 - p2) / 8
        
        # Check Midpoint (INWARD -> BLACK)
        sample_pt = mid + vec_to_center * edge_depth
        sx, sy = int(sample_pt[0]), int(sample_pt[1])
        if 0 <= sx < w and 0 <= sy < h:
            if binary[sy, sx] == 0: # If it's black
                black_count += 1
        
        # Check corner p1 (OUTWARD -> WHITE)
        vec_corner = centroid - p1
        dist_c = np.linalg.norm(vec_corner)
        if dist_c > 0: vec_corner /= dist_c
        
        # Move OUTWARD
        sample_corner = p1 - vec_corner * (edge_depth * 1.2)
        cx, cy = int(sample_corner[0]), int(sample_corner[1])
        if 0 <= cx < w and 0 <= cy < h:
            if binary[cy, cx] > 0: # If it's white
                white_count += 1

    # If most of our samples match expectations
    # We now check 8 points (4 mids + 4 corners). Allow some noise.
    return black_count > 3 and white_count > 3

def desired_quad(binary, corners):
    """
    Checks for validity (or desirability) of the quad
    """
    # 1. Check Area (Shoelace formula) to reject small noise
    x = corners[:, 0]
    y = corners[:, 1]
    area = 0.5 * np.abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))
    if area < 400: 
        return False

    # 2. Check Aspect Ratio to reject long strips
    sides = [np.linalg.norm(corners[i] - corners[(i+1)%4]) for i in range(4)]
    # A square in perspective shouldn't have one side 4x longer than another
    if max(sides) > 4.0 * min(sides):
        return False

    if not has_decent_angles(corners):
        return False
    if not verify_tag_polarity(binary, np.array(corners)):
        return False
    return True


def readtag(binary, corners):
    """
    Decode the tag ID and orientation by sampling the interior bits.
    """
    centroid = np.mean(corners, axis=0)
    
    # 1. Find the white orientation marker (Bottom-Left)
    # The marker is at grid (5,2) which is the Bottom-Left of the inner 4x4 block.
    br_idx = 0
    for i in range(4):
        # Sample 40% from corner to centroid (inner border region)
        pos = corners[i]*0.4 + centroid*0.6
        if binary[int(pos[1]), int(pos[0])] > 0: # Found the white corner
            br_idx = i
            break
            
    # If bl_idx is Bottom-Left, then Top-Left is the next one clockwise
    tl_idx = (br_idx + 2) % 4
    
    # 2. Read ID bits
    # Re-order corners so [0]=TL, [1]=TR, [2]=BR, [3]=BL
    ordered_corners = np.roll(corners, -tl_idx, axis=0)
    
    tag_id = 0
    # Sample bits: TL(Bit1), TR(Bit2), BR(Bit3), BL(Bit4)
    # These are in the innermost 2x2 block, very close to centroid
    for i in range(3, -1, -1):
        # Sample 15% from corner to centroid (innermost region)
        pos = ordered_corners[i]*0.15 + centroid*0.85
        bit = 1 if binary[int(pos[1]), int(pos[0])] > 0 else 0
        # Construct ID: Bit1 is LSB
        tag_id = tag_id | (bit << i)
        
    return tag_id, tl_idx

def process_frame(frame_color):
    """
    Main function to process a single frame and detect AR tags.
    """
    binary = detect.rgb_to_bin(frame_color)
    output_img = np.zeros_like(frame_color)
     # 4. If exactly 4 corners, highlight as a candidate
    all_corners = detect.get_contours(binary)

    for corners in all_corners:
        if len(corners) == 4:
            if not desired_quad(binary, corners):
                continue

            pts = np.array(corners, np.int32).reshape((-1, 1, 2))
            centroid = np.mean(corners, axis=0)
            tag, _ = readtag(binary, corners)

            cv2.polylines(output_img, [pts], True, (0, 255, 0), 2)
            for c in corners:
                cv2.circle(output_img, (int(c[0]), int(c[1])), 5, (0, 0, 255), -1)
            cv2.putText(output_img, f"ID:{tag}", (int(centroid[0])-10, int(centroid[1])), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 5)

    return output_img