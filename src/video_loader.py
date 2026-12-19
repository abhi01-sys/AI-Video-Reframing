import cv2
import matplotlib.pyplot as plt

video_path = "sample.mp4"

cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("Error opening video")
    exit()

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

fps = cap.get(cv2.CAP_PROP_FPS)

total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

duration = total_frames / fps if fps > 0 else 0

print("Width:", width)
print("Height:", height)
print("FPS:", fps)
print("Total Frames:", total_frames)
print("Duration:", duration)

ret, frame = cap.read()

# OpenCV uses BGR; Matplotlib expects RGB
frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

plt.imshow(frame_rgb)
plt.title("First Video Frame")
plt.axis("off")
plt.show()