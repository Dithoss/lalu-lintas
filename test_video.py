import cv2
from pathlib import Path

video_path = Path("dataset/videos/cam9.mp4")

print("Path:", video_path.resolve())
print("File exists:", video_path.exists())

cap = cv2.VideoCapture(str(video_path))

print("Video opened:", cap.isOpened())

ret, frame = cap.read()

print("Frame readable:", ret)

cap.release()