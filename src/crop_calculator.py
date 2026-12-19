
import cv2

def calculate_crop(frame, center_x):

    height, width = frame.shape[:2]

    # Target aspect ratio = 9:16
    crop_width = int(height * 9 / 16)
    crop_height = height

    # Calculate left coordinate
    left = int(center_x - crop_width / 2)

    # Prevent crop from going outside the frame
    left = max(0, min(left, width - crop_width))

    right = left + crop_width

    # Extract crop
    cropped_frame = frame[
        0:crop_height,
        left:right
    ]

    # Resize to standard vertical resolution
    output_frame = cv2.resize(
        cropped_frame,
        (1080, 1920)
    )

    return output_frame
