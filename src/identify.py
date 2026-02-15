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

def desired_quad(binary, corners):
    """
    Checks for validity (or desirability) of the quad
    """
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
    orientation = 0
    for ori in range(4):
        pos = corners[ori]*0.4 + centroid*0.6
        if binary[int(pos[1]), int(pos[0])] > 0: # white
            orientation = ori+1
            break
    ans = 0
    for i in range(4):
        pos = corners[(orientation+1-i)%4]*0.1 + centroid*0.9
        bit = binary[int(pos[1]), int(pos[0])] == 1
        ans = (ans << 1) | bit
    return ans, orientation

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