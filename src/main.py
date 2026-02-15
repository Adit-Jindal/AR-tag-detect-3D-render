import cv2 # OpenCV - Only for video capture and display
import argparse
from utils import * # Define custom CV functions in utils.py
import identify
import detect
import superimpose
import matplotlib.pyplot as plt
import ar
import utils

def apply_overlay_overwrite(original_frame, overlay):
    """
    Overwrites pixels in the original frame where the overlay is non-zero.
    """
    # 1. Create a mask: True where ANY color channel is greater than 0
    # .any(axis=-1) checks across the Blue, Green, and Red channels
    mask = np.any(overlay > 0, axis=-1)

    # 2. Use the mask to overwrite the original pixels
    # This says: "At every [y, x] where mask is True, set frame color to overlay color"
    output = original_frame.copy()
    output[mask] = overlay[mask]

    return output

def main():
    parser = argparse.ArgumentParser(description="AR Tag Detection and Overlay")
    parser.add_argument("--video", type=str, help="Path to video file. If not provided, webcam (0) is used.", default=None)
    parser.add_argument("--template", type=str, help="Path to template image for overlay.", default=None)
    parser.add_argument("--model", type=str, help="Path to .obj model for 3D projection.", default=None)
    parser.add_argument("--sampling_rate", type=int, help="Process every Nth frame for efficiency.", default=1)
    parser.add_argument("--task", type=int, choices=[1, 2, 3], help="Task number to execute (1, 2, or 3).", default=1)
    parser.add_argument("--intrinsics", type=str, help="Path to camera intrinsics file (for Task 3).", default="./assets/videos_and_intrinsics/intrinsics.txt")

    args = parser.parse_args()

    video_source = args.video if args.video else 0
    task = args.task
    cap = cv2.VideoCapture(video_source)

    if not cap.isOpened():
        print(f"Error opening source: {video_source}")
        return

    if task == 1:
        overlay_template = None
        i = 0
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            if overlay_template is None:
                overlay_template = np.zeros_like(frame)

            i = (i+1) % args.sampling_rate
            if (i == 0):
                overlay_template = identify.process_frame(frame)

            frame = apply_overlay_overwrite(frame, overlay_template)
            # frame = detect.rgb_to_bin(frame)

            cv2.imshow("Frame", frame)

            c = cv2.waitKey(1) & 0xFF
            if c == ord('q'):
                break            
        cap.release()
        cv2.destroyAllWindows()

    elif task == 2:
        overlay_template = None
        i = 0
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            if overlay_template is None:
                overlay_template = np.zeros_like(frame)

            i = (i+1) % args.sampling_rate
            if (i == 0):
                overlay_template = superimpose.superimpose(frame, './assets/iitd_logo_template.jpg')

            frame = apply_overlay_overwrite(frame, overlay_template)

            cv2.imshow("Frame", frame)

            c = cv2.waitKey(1) & 0xFF
            if c == ord('q'):
                break
        cap.release()
        cv2.destroyAllWindows()

    elif task == 3:
        K = None
        K_path = args.intrinsics
        with open(K_path) as f:
            code = f.read()
        namespace = {"np":np}
        exec(code, namespace)
        K = namespace["K"]
        obj = OBJ('./assets/model3.obj', swapyz=True)

        overlay_template = None
        i = 0
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            if overlay_template is None:
                overlay_template = frame

            i = (i+1) % args.sampling_rate
            if (i==0):
                proj = ar.impose_3d_obj(frame, K)
                if proj is not None:
                    overlay_template = render(frame, obj, proj, np.zeros((200,200)))
            
            cv2.imshow("Frame", overlay_template)

            c = cv2.waitKey(1) & 0xFF
            if c == ord('q'):
                break
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
