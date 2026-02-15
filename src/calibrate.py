import argparse
import cv2
import numpy as np
import time
import sys


def create_object_points(inner_rows, inner_cols, square_size):
    grid = np.zeros((inner_rows * inner_cols, 3), dtype=np.float32)
    coords = np.indices((inner_cols, inner_rows)).T.reshape(-1, 2)
    grid[:, :2] = coords * square_size
    return grid


def main():
    parser = argparse.ArgumentParser(description="Auto webcam calibration")
    parser.add_argument("--rows", type=int, default=7)
    parser.add_argument("--cols", type=int, default=10)
    parser.add_argument("--square", type=float, default=25.0)
    parser.add_argument("--out", type=str, default="K_matrix.txt")
    args = parser.parse_args()

    pattern_size = (args.cols, args.rows)
    obj_template = create_object_points(args.rows, args.cols, args.square)

    object_points = []
    image_points = []

    cam = cv2.VideoCapture(0)
    if not cam.isOpened():
        sys.exit("Error: Webcam not available")

    capture_interval = 2.0  # seconds
    max_views = 20
    last_capture = 0

    print("Move checkerboard around slowly.")
    print("Capturing automatically every 2 seconds.")
    print("Press ESC to stop early.\n")

    while len(object_points) < max_views:
        ok, frame = cam.read()
        if not ok:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        detected, corners = cv2.findChessboardCorners(gray, pattern_size)

        preview = frame.copy()

        if detected:
            refined = cv2.cornerSubPix(
                gray,
                corners,
                (9, 9),
                (-1, -1),
                (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 40, 1e-4),
            )

            cv2.drawChessboardCorners(preview, pattern_size, refined, detected)

            now = time.time()
            if now - last_capture >= capture_interval:
                object_points.append(obj_template.copy())
                image_points.append(refined)
                last_capture = now
                print(f"Captured view {len(object_points)}/{max_views}")

        cv2.putText(preview,
                    f"Views: {len(object_points)}/{max_views}",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9, (0, 255, 0), 2)

        cv2.imshow("Auto Calibration", preview)

        if cv2.waitKey(1) == 27:  # ESC
            break

    cam.release()
    cv2.destroyAllWindows()

    if len(object_points) < 10:
        print("Not enough valid captures for calibration.")
        return

    print("\nRunning calibration...")
    rms, K, distortion, rvecs, tvecs = cv2.calibrateCamera(
        object_points,
        image_points,
        gray.shape[::-1],
        None,
        None
    )

    print(f"RMS reprojection error: {rms:.5f}")
    print("Intrinsic matrix:\n", K)

    # Save K as plain numeric 3x3 text
    with open(args.out, "w") as file:
        for row in K:
            file.write(" ".join(f"{value:.10f}" for value in row) + "\n")

    print(f"\nSaved intrinsic matrix to {args.out}")


if __name__ == "__main__":
    main()
