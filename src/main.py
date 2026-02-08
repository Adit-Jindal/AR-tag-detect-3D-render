import cv2 # OpenCV - Only for video capture and display
import argparse
from utils import * # Define custom CV functions in utils.py
import task1
import matplotlib.pyplot as plt

def main():
    parser = argparse.ArgumentParser(description="AR Tag Detection and Overlay")
    parser.add_argument("--video", type=str, help="Path to video file. If not provided, webcam (0) is used.", default=None)
    parser.add_argument("--template", type=str, help="Path to template image for overlay.", default=None)
    parser.add_argument("--model", type=str, help="Path to .obj model for 3D projection.", default=None)
    
    args = parser.parse_args()
    
    video_source = args.video if args.video else 0
    cap = cv2.VideoCapture(video_source)
    
    if not cap.isOpened():
        print(f"Error opening source: {video_source}")
        return
        
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame = task1.rgb_to_bin(frame)
        frame = task1.edge_by_xor(frame)

        cv2.imshow("Frame", frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break            
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
