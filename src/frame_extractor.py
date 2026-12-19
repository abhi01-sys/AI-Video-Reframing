import cv2
import matplotlib.pyplot as plt

video_path = "sample.mp4"

cap = cv2.VideoCapture(video_path)

total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

# Select 10 equally spaced frame positions  --- ML : uniform temporal sampling ----
frame_indices = [
    int(i * (total_frames - 1) / 9)
    for i in range(10)
]

frames = []

for index in frame_indices:

    cap.set(cv2.CAP_PROP_POS_FRAMES, index)

    ret, frame = cap.read()

    if ret:
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(frame)

cap.release()

# Display extracted frames
fig, axes = plt.subplots(2, 5, figsize=(15, 7))

for i, ax in enumerate(axes.flat):

    ax.imshow(frames[i])
    ax.set_title(f"Frame {frame_indices[i]}")
    ax.axis("off")

plt.tight_layout()
plt.show()

print("Extracted frames:", len(frames))
